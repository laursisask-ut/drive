#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TorchModel TorchModel;

TorchModel* torch_model_load(
    const char* model_path,
    const char* model_name,
    int num_agents);

void torch_model_forward(TorchModel* net, float* observations, int* actions);

// One V(s) per observation row, valid until the next forward call or free.
// Returns NULL before the first forward pass or if the latest one failed.
const float* torch_model_values(const TorchModel* net);

void torch_model_free(TorchModel* net);

#ifdef __cplusplus
}
#endif
