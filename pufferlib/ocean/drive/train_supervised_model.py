import random
import os

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataset import random_split
import torch.nn.functional as F
from tqdm import tqdm
import wandb


from pufferlib.ocean.torch import Wayformer
from pufferlib.ocean.drive.observation import (
    EGO_FEATURES, GOAL_SPEED_IDX, HISTORY_START, JERK_LAT, JERK_LONG, MAX_GOAL_SPEED, REVERSE_ENABLED_IDX,
)

class PregeneratedDataset(Dataset):
    def __init__(self, archive_path):
        super().__init__()
        with np.load(archive_path) as data:
            inputs = data["inputs"]
            if inputs.ndim != 3 or inputs.shape[-1] != EGO_FEATURES + 63 * 7 + 200 * 7:
                raise ValueError("Wrong input shape: regenerate supervised_data.npz with create_supervised_data.py")
            self.inputs = torch.from_numpy(inputs).to(torch.float32)
            # Hide reward preferences and all history in both splits, keeping the full shape.
            self.inputs[..., :10] = 0
            self.inputs[..., HISTORY_START:EGO_FEATURES] = 0
            self.actions = torch.from_numpy(data["actions"]).to(torch.int64)
            self.waypoints = torch.from_numpy(data["waypoints"]).to(torch.float32)
            self.waypoint_masks = torch.from_numpy(data["waypoint_masks"]).to(torch.bool)
        assert self.inputs.shape[:2] == self.actions.shape[:2]

    def __len__(self):
        return self.inputs.size(0)

    def __getitem__(self, index):
        return self.inputs[index], self.actions[index], self.waypoints[index], self.waypoint_masks[index]

class FlattenedDataset(Dataset):
    def __init__(self, nested_dataset):
        super().__init__()
        self.nested_dataset = nested_dataset
        self.steps = nested_dataset[0][0].shape[0] if len(nested_dataset) else 0

    def __len__(self):
        return len(self.nested_dataset) * self.steps

    def __getitem__(self, index):
        inputs, actions, waypoints, waypoint_mask = self.nested_dataset[index // self.steps]
        return inputs[index % self.steps], actions[index % self.steps], waypoints[index % self.steps], waypoint_mask[index % self.steps]

def main():
    torch.manual_seed(2027)
    torch.set_float32_matmul_precision("high")
    random.seed(2026)

    model = Wayformer()

    # Zero-input weights stay zero during training, so deployment ignores these
    # features too. Preferences enter through both a token and FiLM conditioning.
    # Reverse permission can learn a weight if a scenario explicitly enables it.
    zero_columns = [
        i for i, obs_index in enumerate(model.encoder.ego_state_indices)
        if obs_index == REVERSE_ENABLED_IDX or HISTORY_START <= obs_index < model.encoder.ego_dim
    ]
    with torch.no_grad():
        model.encoder.ego_state_proj[0].weight[:, zero_columns] = 0
        model.encoder.reward_pref_proj[0].weight.zero_()
        model.encoder.reward_film[0].weight.zero_()

    epochs = int(os.environ.get("EPOCHS", "10"))
    batch_size = int(os.environ.get("BATCH_SIZE", 1024))

    wandb.login()
    wandb.init(project="drive-supervised", config={"epochs": epochs, "batch_size": batch_size})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    original_model = model
    model = torch.compile(model)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    dataset = PregeneratedDataset("supervised_data.npz")
    train_dataset, val_dataset = random_split(dataset, [0.9, 0.1])
    # Match the 1 m/s arrival limit used by the simulator on evaluation maps.
    dataset.inputs[val_dataset.indices, :, GOAL_SPEED_IDX] = 1.0 / MAX_GOAL_SPEED

    train_loader = DataLoader(FlattenedDataset(train_dataset), batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(FlattenedDataset(val_dataset), batch_size=batch_size)

    for epoch in range(epochs):
        print(f"starting epoch {epoch}")

        train_loss_sum = 0
        train_long_accuracy = 0
        train_lat_accuracy = 0
        train_updates = 0
        bar = tqdm(train_loader)
        for inputs, target_actions, _waypoints, _waypoint_masks in bar:
            inputs = inputs.to(device)
            target_actions = target_actions.to(device)
            model.train()

            optimizer.zero_grad()
            (long_logits, lat_logits), _value = model(inputs)
            longitudinal_jerk_loss = F.cross_entropy(long_logits, target_actions[:, 0])
            lateral_jerk_loss = F.cross_entropy(lat_logits, target_actions[:, 1])
            loss = longitudinal_jerk_loss + lateral_jerk_loss
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            wandb.log({
                "batch_longitudinal_jerk_loss": longitudinal_jerk_loss.item(),
                "batch_lateral_jerk_loss": lateral_jerk_loss.item(),
                "batch_loss": loss.item(),
                "grad_norm": grad_norm.item()
            })
            optimizer.step()
            train_loss_sum += loss.item()

            with torch.no_grad():
                train_long_accuracy += (torch.argmax(long_logits, dim=1) == target_actions[:, 0]).float().mean()
                train_lat_accuracy += (torch.argmax(lat_logits, dim=1) == target_actions[:, 1]).float().mean()

            train_updates += 1
            bar.set_description(
                f"Train loss: {train_loss_sum / train_updates:.5f}, "
                f"longitudinal jerk accuracy: {train_long_accuracy / train_updates:.5f}, "
                f"lateral jerk accuracy: {train_lat_accuracy / train_updates:.5f}"
            )

        with torch.no_grad():
            model.eval()
            loss_sum = 0
            val_long_accuracy = 0
            val_lat_accuracy = 0
            long_preds = []
            long_targets = []
            lat_preds = []
            lat_targets = []
            for inputs, target_actions, _waypoints, _waypoint_masks in val_loader:
                inputs = inputs.to(device)
                target_actions = target_actions.to(device)
                (long_logits, lat_logits), _value = model(inputs)
                loss_sum += F.cross_entropy(long_logits, target_actions[:, 0])
                loss_sum += F.cross_entropy(lat_logits, target_actions[:, 1])
                val_long_accuracy += (torch.argmax(long_logits, dim=1) == target_actions[:, 0]).float().mean()
                val_lat_accuracy += (torch.argmax(lat_logits, dim=1) == target_actions[:, 1]).float().mean()

                long_preds += torch.argmax(long_logits, dim=1).tolist()
                long_targets += target_actions[:, 0].tolist()

                lat_preds += torch.argmax(lat_logits, dim=1).tolist()
                lat_targets += target_actions[:, 1].tolist()

            print(f"Train loss: {train_loss_sum / train_updates:.5f}, validation loss: {loss_sum / len(val_loader):.5f}, "
                    f"train longitudinal jerk accuracy: {train_long_accuracy / train_updates:.4f}, "
                    f"validation longitudinal jerk accuracy: {val_long_accuracy / len(val_loader):4f}, "
                    f"train lateral jerk accuracy: {train_lat_accuracy / train_updates:.4f}, "
                    f"validation lateral jerk accuracy: {val_lat_accuracy / len(val_loader):.4f}")

            longitudinal_jerk_confusion_matrix = wandb.plot.confusion_matrix(
                preds=long_preds,
                y_true=long_targets,
                class_names=list(JERK_LONG),
                title="Longitudinal Jerk Confusion Matrix"
            )

            lateral_jerk_confusion_matrix = wandb.plot.confusion_matrix(
                preds=lat_preds,
                y_true=lat_targets,
                class_names=list(JERK_LAT),
                title="Lateral Jerk Confusion Matrix"
            )

            wandb.log({
                "epoch": epoch,
                "train_loss": train_loss_sum / train_updates,
                "validation_loss": (loss_sum / len(val_loader)).item(),
                "train_longitudinal_jerk_accuracy": train_long_accuracy / train_updates,
                "validation_longitudinal_jerk_accuracy": val_long_accuracy / len(val_loader),
                "train_lateral_jerk_accuracy": train_lat_accuracy / train_updates,
                "validation_lateral_jerk_accuracy": val_lat_accuracy / len(val_loader),
                "learning_rate": scheduler.get_last_lr()[0],
                "longitudinal_jerk_confusion_matrix": longitudinal_jerk_confusion_matrix,
                "lateral_jerk_confusion_matrix": lateral_jerk_confusion_matrix
            })

        scheduler.step()
        torch.save(original_model.state_dict(), "supervised_wayformer.pt")


if __name__ == "__main__":
    main()
