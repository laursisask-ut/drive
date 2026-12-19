#include <time.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <math.h>
#include <raylib.h>
#include "rlgl.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdbool.h>
#include "error.h"
#include "drive.h"
#include "torch_model.h"
#include "libgen.h"
#include "../env_config.h"
#define TRAJECTORY_LENGTH_DEFAULT 91

typedef struct {
    int pipefd[2];
    pid_t pid;
} VideoRecorder;

bool OpenVideo(VideoRecorder *recorder, const char *output_filename, int width, int height) {
    if (pipe(recorder->pipefd) == -1) {
        fprintf(stderr, "Failed to create pipe\n");
        return false;
    }

    recorder->pid = fork();
    if (recorder->pid == -1) {
        fprintf(stderr, "Failed to fork\n");
        return false;
    }

    char size_str[64];
    snprintf(size_str, sizeof(size_str), "%dx%d", width, height);

    if (recorder->pid == 0) { // Child process: run ffmpeg
        close(recorder->pipefd[1]);
        dup2(recorder->pipefd[0], STDIN_FILENO);
        close(recorder->pipefd[0]);
        // Close all other file descriptors to prevent leaks
        for (int fd = 3; fd < 256; fd++) {
            close(fd);
        }
        execlp("ffmpeg", "ffmpeg",
               "-y",
               "-f", "rawvideo",
               "-pix_fmt", "rgba",
               "-s", size_str,
               "-r", "10",
               "-i", "-",
               "-c:v", "libx264",
               "-pix_fmt", "yuv420p",
               "-preset", "ultrafast",
               "-crf", "23",
               "-loglevel", "error",
               output_filename,
               NULL);
        TraceLog(LOG_ERROR, "Failed to launch ffmpeg");
        return false;
    }

    close(recorder->pipefd[0]); // Close read end in parent
    return true;
}

void WriteFrame(VideoRecorder *recorder, int width, int height) {
    unsigned char *screen_data = rlReadScreenPixels(width, height);
    write(recorder->pipefd[1], screen_data, width * height * 4 * sizeof(*screen_data));
    RL_FREE(screen_data);
}

void CloseVideo(VideoRecorder *recorder) {
    close(recorder->pipefd[1]);
    waitpid(recorder->pid, NULL, 0);
}

static void draw_priority_gate(float x, float y, float dx, float dy, Color color) {
    Vector3 base = {x, y, 1.3f};
    Vector3 tip = {x + 2.5f * dx, y + 2.5f * dy, base.z};
    Vector3 left = {-dy, dx, 0};
    DrawTriangle3D(Vector3Subtract(base, left), tip, Vector3Add(base, left), color);
}

static void draw_priority_crosswalks(const Drive* env, Camera3D camera, Color shade) {
    const PriorityTracker* tracker = env->priority_tracker;
    int height = GetRenderHeight();
    if (!tracker->crosswalk_count || height <= 0 || camera.fovy <= 0) return;
    double pixel = (double)camera.fovy / height;
    double half_width = .5 * GetRenderWidth() * pixel;
    double xmin = camera.target.x - half_width, xmax = camera.target.x + half_width;
    double ymin = camera.target.y - .5 * camera.fovy;

    // Clip one horizontal span per visible pixel row against the reward
    // footprint. A bent crossing can cover several disjoint spans on a row.
    rlBegin(RL_QUADS);
    for (int i = crosswalk_first_candidate(tracker, xmin); i < tracker->crosswalk_count; i++) {
        const PriorityShape* shape = &tracker->crosswalks[i].shape;
        if (shape->xmin > xmax) break;
        double left = fmax(xmin, shape->xmin), right = fmin(xmax, shape->xmax);
        if (left >= right || shape->ymax < ymin || shape->ymin > ymin + camera.fovy) continue;
        int light = crosswalk_light_color(env, &tracker->crosswalks[i]);
        Color color = light == TRAFFIC_LIGHT_OFF ? shade : traffic_light_render_color(light);
        rlColor4ub(color.r, color.g, color.b, shade.a);
        int first = (int)fmax(0, floor((shape->ymin - ymin) / pixel));
        int end = (int)fmin(height, ceil((shape->ymax - ymin) / pixel));
        for (int row = first; row < end; row++) {
            double y = ymin + (row + .5) * pixel;
            double start = 0, enter, leave;
            while (crosswalk_clip(shape, left, y, right, y, start, &enter, &leave)) {
                float x0 = left + fmax(0, enter) * (right - left);
                float x1 = left + fmin(1, leave) * (right - left);
                float y0 = ymin + row * pixel, y1 = ymin + (row + 1) * pixel;
                rlVertex3f(x0, y0, 0);
                rlVertex3f(x1, y0, 0);
                rlVertex3f(x1, y1, 0);
                rlVertex3f(x0, y1, 0);
                if (leave >= 1) break;
                start = nextafter(leave, INFINITY);
            }
        }
    }
    rlEnd();
}

static void draw_priority_rules(Drive* env, uint8_t* highlights, Camera3D camera) {
    memset(highlights, HIGHLIGHT_NONE, env->num_objects * sizeof(*highlights));
    if (!env->priority_tracker) return;
    if (env->priority_tracker->corridor_blockers)
        for (int actor = 0; actor < env->num_objects; actor++)
            if (env->priority_tracker->corridor_blockers[actor]) highlights[actor] = HIGHLIGHT_PRIORITY_CONFLICT;
    static const Color gate_colors[] = {
        [PRIORITY_YIELD] = RED,
        [PRIORITY_MAIN] = GREEN,
        [PRIORITY_RIGHT] = PINK,
        [PRIORITY_SIGNAL] = SKYBLUE,
    };
    const Color shade = Fade(YELLOW, 0.25f);
    draw_priority_crosswalks(env, camera, shade);
    PriorityViewArea areas[PRIORITY_AREAS];
    int area_count = 0;
    for (size_t index = 0; index < PRIORITY_AREAS; index++) {
        const PriorityAreaState* area = &env->priority_tracker->areas[index];
        if (!area->enabled) continue;
        const PriorityShape* shape = &priority_shapes[index];
        const PriorityPoint* vertices = priority_vertices + shape->vertex;
        Vector3 origin = {vertices[0].x, vertices[0].y, 0};
        for (int vertex = 1; vertex + 1 < shape->vertices; vertex++) {
            Vector3 current = {vertices[vertex].x, vertices[vertex].y, 0};
            Vector3 next = {vertices[vertex + 1].x, vertices[vertex + 1].y, 0};
            DrawTriangle3D(origin, next, current, shade);
        }
        int signed_yield = 0;
        for (int idx = shape->gate; idx < shape->gate + shape->gates; idx++) {
            const PriorityGate* gate = &priority_gates[idx];
            int role = priority_role(env, idx);
            if (role == PRIORITY_YIELD && !shape->ring_points) signed_yield = 1;
            if (!shape->ring_points || role != PRIORITY_MAIN)
                draw_priority_gate(gate->x, gate->y, gate->dx, gate->dy, gate_colors[role]);
        }
        areas[area_count++] = (PriorityViewArea){index, signed_yield};
        for (int i = shape->loop; i < shape->loop + shape->loops; i++) {
            const PriorityLoop* loop = &priority_loops[i];
            const PriorityPoint* p = priority_loop_vertices + loop->vertex;
            for (int j = 0, k = loop->vertices - 1; j < loop->vertices; k = j++) {
                DrawLine3D((Vector3){p[k].x, p[k].y, 1.3f}, (Vector3){p[j].x, p[j].y, 1.3f}, GREEN);
            }
        }
    }
    if (area_count) highlight_main_road_approaches(env, areas, area_count, highlights);
}

static void draw_ttc_trajectories(Drive* env) {
    int steps = ttc_prediction_steps(env, SAFETY_TIME_SECONDS);
    TTCPose points[steps + 1];
    for (int rank = 0; rank < env->num_controllable_agents; rank++) {
        const Entity* vehicle = &env->entities[observation_actor_index(env, rank)];
        if (vehicle->type != VEHICLE || vehicle->x == INVALID_POSITION ||
            vehicle->y == INVALID_POSITION || !isfinite(vehicle->x) || !isfinite(vehicle->y)) continue;
        predict_vehicle_trajectory(env, vehicle, SAFETY_TIME_SECONDS, points);
        for (int i = 1; i <= steps; i++) {
            // Road centerlines render at z=1; keep predictions visible above them.
            Vector3 start = {points[i - 1].x, points[i - 1].y, 1.2f};
            Vector3 end = {points[i].x, points[i].y, 1.2f};
            if (Vector3DistanceSqr(start, end) < 1e-8f) continue;
            DrawCylinderEx(start, end, 0.24f, 0.24f, 6, LIME);
        }
    }
}

static const Color agent_blues[] = {
    { 24, 128, 255, 255}, {137, 228, 255, 255}, { 80,  80, 255, 255},
    {  0, 184, 235, 255}, {165, 176, 255, 255}, { 40,  86, 185, 255},
};
enum { AGENT_BLUE_COUNT = sizeof(agent_blues) / sizeof(agent_blues[0]) };

static int compare_agent_labels(const void* a, const void* b) {
    return ((const AgentLabel*)a)->agent_index - ((const AgentLabel*)b)->agent_index;
}

static void draw_right_aligned(const char* text, int right, int y, int size, Color color) {
    DrawText(text, right - MeasureText(text, size), y, size, color);
}

// Return the horizontal space occupied by the table for the optional reward graph.
static int draw_agent_table(AgentLabel* labels, int count, const Color* colors, const float* values) {
    if (!count) return 0;
    qsort(labels, count, sizeof(*labels), compare_agent_labels);

    // Integer multiples of raylib's 10 px font keep the text sharp in the video.
    int scale = (int)Clamp(roundf(fminf(GetScreenWidth(), GetScreenHeight()) / 420), 1, 4);
    int margin = 6 * scale, width = 124 * scale, row_height = 16 * scale;
    int size = 10 * scale, padding = 6 * scale;
    int agent_left = margin + padding, speed_right = margin + 72 * scale, value_right = margin + width - padding;
    int max_rows = (GetScreenHeight() - 2 * margin) / row_height - 1;
    if (max_rows < 1) return 0;
    int rows = count > max_rows ? max_rows - 1 : count;
    int height = (1 + rows + (count > rows)) * row_height;
    Color background = {12, 19, 31, 232};

    // Supplement similar shades with the row ID in crowded scenes.
    if (labels[count - 1].agent_index >= AGENT_BLUE_COUNT) {
        for (int i = 0; i < rows; i++) {
            const char* id = TextFormat("%d", labels[i].agent_index);
            int x = (int)labels[i].screen_pos.x + 12, y = (int)labels[i].screen_pos.y - 28;
            DrawRectangle(x - 3, y, MeasureText(id, 20) + 6, 20, background);
            DrawText(id, x, y, 20, WHITE);
        }
    }

    Color header = {173, 197, 222, 255};
    DrawRectangle(margin, margin, width, height, background);
    int y = margin + (row_height - size) / 2;
    DrawText("Agent", agent_left, y, size, header);
    draw_right_aligned("km/h", speed_right, y, size, header);
    draw_right_aligned("Value", value_right, y, size, header);
    DrawRectangle(margin, margin + row_height, width, 1, (Color){65, 85, 108, 255});

    for (int i = 0; i < rows; i++) {
        int agent = labels[i].agent_index;
        y += row_height;
        DrawRectangle(agent_left, y + scale, 8 * scale, 8 * scale, colors[agent]);
        DrawText(TextFormat("%d", agent), agent_left + 12 * scale, y, size, WHITE);
        draw_right_aligned(TextFormat("%.1f", labels[i].speed_kph), speed_right, y, size, WHITE);
        const char* value = values && isfinite(values[agent]) ? TextFormat("%.3f", values[agent]) : "-";
        draw_right_aligned(value, value_right, y, size, WHITE);
    }
    if (count > rows) DrawText(TextFormat("+%d more", count - rows), agent_left, y + row_height, size, header);
    return margin + width;
}

void renderTopDownView(Drive* env, Client* client, float map_height, int obs, int lasers, int trajectories, int frame_count, float* path, int log_trajectories, int show_grid, float* reward_log, const float* values) {

    BeginDrawing();
    AgentLabel labels[MAX_AGENTS];
    int label_count = 0;

    // Map coordinates need not be centered on the world origin.
    float center_x = (env->grid_map->top_left_x + env->grid_map->bottom_right_x) * 0.5f;
    float center_y = (env->grid_map->top_left_y + env->grid_map->bottom_right_y) * 0.5f;
    // Top-down orthographic camera
    Camera3D camera = {0};
    camera.position = (Vector3){ center_x, center_y, 500.0f };  // above the scene
    camera.target   = (Vector3){ center_x, center_y, 0.0f };
    camera.up       = (Vector3){ 0.0f, -1.0f, 0.0f };
    camera.fovy     = map_height;
    camera.projection = CAMERA_ORTHOGRAPHIC;

    const char* follow_agent = getenv("FOLLOW_AGENT");
    if (follow_agent && strcmp(follow_agent, "1") == 0 && env->active_agent_count >= 1) {
        int idx = env->active_agent_indices[0];
        Entity* e = &env->entities[idx];
        if (e->reached_final_goal) {
            camera.position = (Vector3){e->goal_position_x, e->goal_position_y, 50.0f};
            camera.target = (Vector3){e->goal_position_x, e->goal_position_y, 0.0f};
            camera.fovy = 150;
        } else {
            camera.position = (Vector3){e->x, e->y, 50.0f};
            camera.target = (Vector3){e->x, e->y, 0.0f};
            camera.fovy = 150;
        }
    }

    Color road = (Color){35, 35, 37, 255};
    ClearBackground(road);
    BeginMode3D(camera);
    rlEnableDepthTest();
    if (client->priority_highlights) draw_priority_rules(env, client->priority_highlights, camera);

    // Draw human replay trajectories if enabled
    if(log_trajectories){
    for(int i=0; i<env->active_agent_count; i++){
        int idx = env->active_agent_indices[i];
        Vector3 prev_point = {0};
        bool has_prev = false;

        for(int j = 0; j < env->entities[idx].array_size; j++){
            float x = env->entities[idx].traj_x[j];
            float y = env->entities[idx].traj_y[j];
            float valid = env->entities[idx].traj_valid[j];

            if(!valid) {
                has_prev = false;
                continue;
            }

            Vector3 curr_point = {x, y, 0.5f};

            if(has_prev) {
                DrawLine3D(prev_point, curr_point, Fade(LIGHTGREEN, 0.6f));
            }

            prev_point = curr_point;
            has_prev = true;
        }
    }
}

    // Draw agent trajs
    if(trajectories){
        for(int i=0; i<frame_count; i++){
            DrawSphere((Vector3){path[i*2], path[i*2 +1], 0.8f}, 0.5f, YELLOW);
        }
    }

    // Draw scene
    draw_scene(env, client, 1, obs, lasers, show_grid, camera, labels, MAX_AGENTS, &label_count);
    const char* show_ttc_trajectories = getenv("SHOW_TTC_TRAJECTORIES");
    if (show_ttc_trajectories && strcmp(show_ttc_trajectories, "1") == 0)
        draw_ttc_trajectories(env);
    EndMode3D();
    int table_right = draw_agent_table(labels, label_count, client->agent_colors, values);

    const char* visualize_reward = getenv("VISUALIZE_REWARD");
    if (visualize_reward && strcmp(visualize_reward, "1") == 0 && env->active_agent_count >= 1) {
        rlPushMatrix();
        rlTranslatef(table_right, 0, 0);
        reward_log[env->timestep] = env->rewards[0];

        for (int i = 0; i <= env->timestep / 10; i++) {
            float reward = 0;
            for (int j = 0; j < 10; j++) {
                reward += reward_log[i * 10 + j];
            }

            if (reward > 0) {
                DrawRectangle(80 + i * 4, fmax(170 - sqrtf(reward) * 100, 0), 4, sqrtf(reward) * 100, GREEN);
            } else if (reward < 0) {
                DrawRectangle(80 + i * 4, 170, 4, sqrtf(-reward) * 100, RED);
            }
        }
        DrawLineEx((Vector2){75, 170}, (Vector2){80 + ceilf(env->timestep / 10.0f) * 4, 170}, 3, WHITE);
        DrawLineEx((Vector2){75, 20}, (Vector2){75, 320}, 3, WHITE);

        DrawLineEx((Vector2){65, 170 - sqrtf(2) * 100}, (Vector2){80, 170 - sqrtf(2) * 100}, 3, WHITE);
        DrawText("+2", 35, 158 - sqrtf(2) * 100, 24, WHITE);

        DrawLineEx((Vector2){65, 70}, (Vector2){80, 70}, 3, WHITE);
        DrawText("+1", 35, 58, 24, WHITE);

        DrawLineEx((Vector2){65, 170 - sqrtf(0.5) * 100}, (Vector2){80, 170 - sqrtf(0.5) * 100}, 3, WHITE);
        DrawText("+0.5", 20, 158 - sqrtf(0.5) * 100, 24, WHITE);

        DrawLineEx((Vector2){65, 170 - sqrtf(0.1) * 100}, (Vector2){80, 170 - sqrtf(0.1) * 100}, 3, WHITE);
        DrawText("+0.1", 20, 158 - sqrtf(0.1) * 100, 24, WHITE);

        DrawLineEx((Vector2){65, 170 + sqrtf(2) * 100}, (Vector2){80, 170 + sqrtf(2) * 100}, 3, WHITE);
        DrawText("-2", 35, 158 + sqrtf(2) * 100, 24, WHITE);

        DrawLineEx((Vector2){65, 270}, (Vector2){80, 270}, 3, WHITE);
        DrawText("-1", 35, 258, 24, WHITE);

        DrawLineEx((Vector2){65, 170 + sqrtf(0.5) * 100}, (Vector2){80, 170 + sqrtf(0.5) * 100}, 3, WHITE);
        DrawText("-0.5", 20, 158 + sqrtf(0.5) * 100, 24, WHITE);

        DrawLineEx((Vector2){65, 170 + sqrtf(0.1) * 100}, (Vector2){80, 170 + sqrtf(0.1) * 100}, 3, WHITE);
        DrawText("-0.1", 20, 158 + sqrtf(0.1) * 100, 24, WHITE);
        rlPopMatrix();
    }

    EndDrawing();
}

int eval_gif(const char* map_name, const char* policy_name, const char* model_path, const char* model_name, int show_grid, int obs_only, int lasers, int log_trajectories, int frame_skip, float goal_radius, int control_non_vehicles, int init_steps, int control_all_agents, int policy_agents_per_env, int deterministic_selection, const char* view_mode, const char* output_topdown, const char* output_agent, int num_maps, int scenario_length_override) {

    // Parse configuration from INI file
    env_init_config conf = {0};  // Initialize to zero
    const char* ini_file = "pufferlib/config/ocean/drive.ini";
    if(ini_parse(ini_file, handler, &conf) < 0) {
        fprintf(stderr, "Error: Could not load %s. Cannot determine environment configuration.\n", ini_file);
        return -1;
    }

    char map_buffer[100];
    if (map_name == NULL) {
        srand(time(NULL));
        int random_map = rand() % num_maps;
        sprintf(map_buffer, "resources/drive/binaries/map_%03d.bin", random_map); // random map file
        map_name = map_buffer;
    }

    if (frame_skip <= 0) {
        frame_skip = 1;  // Default: render every frame
    }

    // Check if map file exists
    FILE* map_file = fopen(map_name, "rb");
    if (map_file == NULL) {
        RAISE_FILE_ERROR(map_name);
    }
    fclose(map_file);

    FILE* policy_file = fopen(model_path, "rb");
    if (policy_file == NULL) {
        RAISE_FILE_ERROR(model_path);
    }
    fclose(policy_file);
    if (control_all_agents == 1)
        conf.control_all_agents = 1;
    int effective_control_non_vehicles = control_non_vehicles >= 0
        ? control_non_vehicles
        : conf.control_non_vehicles;
    int effective_init_steps = init_steps >= 0 ? init_steps : conf.init_steps;
    int effective_policy_agents = policy_agents_per_env != INT_MIN
        ? policy_agents_per_env
        : conf.num_policy_controlled_agents;
    int effective_deterministic_selection = deterministic_selection
        ? 1
        : conf.deterministic_agent_selection;

    Drive env = {
        .dynamics_model = conf.dynamics_model,
        .reward_vehicle_collision = conf.reward_vehicle_collision,
        .reward_offroad_collision = conf.reward_offroad_collision,
        .reward_ade = conf.reward_ade,
        .goal_radius = conf.goal_radius,
        .dt = conf.dt,
	    .map_name = (char*)map_name,
        .control_non_vehicles = effective_control_non_vehicles,
        .init_steps = effective_init_steps,
        .control_all_agents = conf.control_all_agents,
        .policy_agents_per_env = effective_policy_agents,
        .deterministic_agent_selection = effective_deterministic_selection,
        .export_replay_enabled = true,
        .replay_dir = strdup("replays")
    };
    allocate(&env);

    for (int i = 0; i < env.active_agent_count; i++) {
        Entity* e = &env.entities[env.active_agent_indices[i]];
        e->max_speed = 50/3.6f;
        e->lane_center_reward_coefficient = 3e-3f;
        e->comfort_reward_coefficient = 0.01f;
        e->lane_align_reward_coefficient = 3e-2f;
        e->collision_reward_coefficient = 1.0f;
        e->safety_reward_coefficient = 1.0f;
        e->priority_violation_reward_coefficient = 1.0f;
        e->offroad_reward_coefficient = 1.0f;
        e->stop_line_reward_coefficient = 1.0f;
        e->lane_center_bias = 0.0f;
        e->goal_radius = goal_radius;
    }
    
    if (scenario_length_override != -1) {
        env.scenario_length = scenario_length_override;
    }

    printf("scenario length is %d\n", env.scenario_length);

    // Set which vehicle to focus on for obs mode
    env.human_agent_idx = 0;

    c_reset(&env);
    // Make client for rendering
    Client* client = (Client*)calloc(1, sizeof(Client));
    env.client = client;
    static const float brightness[] = {0.0f, -0.2f, 0.2f};
    Color agent_colors[MAX_AGENTS];
    for (int i = 0; i < env.active_agent_count; i++) {
        int shade = (i / AGENT_BLUE_COUNT) % (sizeof(brightness) / sizeof(brightness[0]));
        agent_colors[i] = ColorBrightness(agent_blues[i % AGENT_BLUE_COUNT], brightness[shade]);
    }
    client->agent_colors = agent_colors;

    float map_width = env.grid_map->bottom_right_x - env.grid_map->top_left_x;
    float map_height = env.grid_map->top_left_y - env.grid_map->bottom_right_y;

    printf("Map size: %.1fx%.1f\n", map_width, map_height);
    float scale = 6.0f; // Can be used to increase the video quality

    // Calculate video width and height; round to nearest even number
    int img_width = (int)roundf(map_width * scale / 2.0f) * 2;
    int img_height = (int)roundf(map_height * scale / 2.0f) * 2;
    InitWindow(img_width, img_height, "Puffer Drive");
    SetTargetFPS(6000);
    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_HIDDEN);

    printf("Active agents in map: %d\n", env.active_agent_count);
    TorchModel* net = torch_model_load(model_path, model_name, env.active_agent_count, env.dynamics_model);
    if (net == NULL) {
        fprintf(stderr, "Error: failed to load model %s from %s\n", model_name, model_path);
        CloseWindow();
        free(client);
        free_allocated(&env);
        return -1;
    }

    int frame_count = env.scenario_length > 0 ? env.scenario_length : TRAJECTORY_LENGTH_DEFAULT;
    frame_count -= env.init_steps;
    frame_count -= 1;
    char filename_topdown[1024];

    if (output_topdown != NULL) {
        strcpy(filename_topdown, output_topdown);
    } else {
        char policy_base[256];
        strcpy(policy_base, policy_name);
        *strrchr(policy_base, '.') = '\0';

        char map[256];
        strcpy(map, basename((char*)map_name));
        *strrchr(map, '.') = '\0';

        // Create video directory if it doesn't exist
        char video_dir[512];
        sprintf(video_dir, "%s/video", policy_base);
        char mkdir_cmd[1024];
        snprintf(mkdir_cmd, sizeof(mkdir_cmd), "mkdir -p \"%s\"", video_dir);
        system(mkdir_cmd);

        sprintf(filename_topdown, "%s/video/%s_topdown.mp4", policy_base, map);
    }

    bool render_topdown = (strcmp(view_mode, "both") == 0 || strcmp(view_mode, "topdown") == 0);

    int rendered_frames = 0;
    double startTime = GetTime();

    VideoRecorder topdown_recorder;
    float reward_log[65536];
    memset(reward_log, 0, 65536 * sizeof(float));

    if (render_topdown) {
        if (!OpenVideo(&topdown_recorder, filename_topdown, img_width, img_height)) {
            CloseWindow();
            return -1;
        }

        printf("Recording topdown view...\n");
        const char* show_priority_rules = getenv("SHOW_PRIORITY_RULES");
        if (show_priority_rules && strcmp(show_priority_rules, "1") == 0 && env.priority_tracker) {
            client->priority_highlights = calloc(env.num_objects, sizeof(*client->priority_highlights));
            if (!client->priority_highlights && env.num_objects) abort();
        }
        for (int i = 0; i <= frame_count; i++) {
            // Evaluate the displayed state once, before applying its actions.
            torch_model_forward(net, env.observations, (int*)env.actions);
            if (i % frame_skip == 0) {
                renderTopDownView(&env, client, map_height, 0, 0, 0, frame_count, NULL, log_trajectories, show_grid, reward_log, torch_model_values(net));
                WriteFrame(&topdown_recorder, img_width, img_height);
                rendered_frames++;
            }
            c_step(&env);
        }
    }

    double endTime = GetTime();
    double elapsedTime = endTime - startTime;
    double writeFPS = (elapsedTime > 0) ? rendered_frames / elapsedTime : 0;

    printf("Wrote %d frames in %.2f seconds (%.2f FPS) to %s \n",
           rendered_frames, elapsedTime, writeFPS, filename_topdown);
    if (render_topdown && env.num_exit_orders > 0 && env.log.n > 0) {
        printf("priority_violations=%.0f collision_rate=%.6f offroad_rate=%.6f\n",
               env.log.priority_violations, env.log.collision_rate / env.log.n,
               env.log.offroad_rate / env.log.n);
    }

    if (render_topdown) {
        CloseVideo(&topdown_recorder);
    }
    CloseWindow();

    // Clean up resources
    free(client->priority_highlights);
    free(client);
    free_allocated(&env);
    torch_model_free(net);
    return 0;
}

int main(int argc, char* argv[]) {
    int show_grid = 0;
    int obs_only = 0;
    int lasers = 0;
    int log_trajectories = 1;
    int frame_skip = 1;
    float goal_radius = 3.0f;
    int init_steps = -1;
    const char* map_name = NULL;
    const char* policy_name = "resources/drive/puffer_drive_weights.bin";
    const char* model_path = "experiments/puffer_drive_ltbsu7h7/model_puffer_drive_000800.pt";
    const char* model_name = "Wayformer";
    int control_all_agents = 0;
    int deterministic_selection = 0;
    int policy_agents_per_env = INT_MIN;
    int control_non_vehicles = -1;
    int num_maps = 100;
    int scenario_length_cli = -1;

    const char* view_mode = "both";  // "both", "topdown", "agent"
    const char* output_topdown = NULL;
    const char* output_agent = NULL;

    // Parse command line arguments
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--show-grid") == 0) {
            show_grid = 1;
        } else if (strcmp(argv[i], "--obs-only") == 0) {
            obs_only = 1;
        } else if (strcmp(argv[i], "--lasers") == 0) {
            lasers = 1;
        } else if (strcmp(argv[i], "--log-trajectories") == 0) {
            log_trajectories = 1;
        } else if (strcmp(argv[i], "--frame-skip") == 0) {
            if (i + 1 < argc) {
                frame_skip = atoi(argv[i + 1]);
                i++; // Skip the next argument since we consumed it
                if (frame_skip <= 0) {
                    frame_skip = 1; // Ensure valid value
                }
            }
        } else if (strcmp(argv[i], "--goal-radius") == 0) {
            if (i + 1 < argc) {
                goal_radius = atof(argv[i + 1]);
                i++;
                if (goal_radius <= 0) {
                    goal_radius = 3.0f; // Ensure valid value
                }
            }
        } else if (strcmp(argv[i], "--map-name") == 0) {
            // Check if there's a next argument for the map path
            if (i + 1 < argc) {
                map_name = argv[i + 1];
                i++; // Skip the next argument since we used it as map path
            } else {
                fprintf(stderr, "Error: --map-name option requires a map file path\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--policy-name") == 0) {
            if (i + 1 < argc) {
                policy_name = argv[i + 1];
                model_path = argv[i + 1];
                i++;
            } else {
                fprintf(stderr, "Error: --policy-name option requires a policy file path\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--model-path") == 0) {
            if (i + 1 < argc) {
                model_path = argv[i + 1];
                i++;
            } else {
                fprintf(stderr, "Error: --model-path option requires a model file path\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--model-name") == 0) {
            if (i + 1 < argc) {
                model_name = argv[i + 1];
                i++;
                if (strcmp(model_name, "Drive") != 0 &&
                    strcmp(model_name, "Wayformer") != 0) {
                    fprintf(stderr, "Error: --model-name must be 'Drive' or 'Wayformer'\n");
                    return 1;
                }
            } else {
                fprintf(stderr, "Error: --model-name option requires Drive or Wayformer\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--view") == 0) {
            if (i + 1 < argc) {
                view_mode = argv[i + 1];
                i++;
                if (strcmp(view_mode, "both") != 0 &&
                    strcmp(view_mode, "topdown") != 0 &&
                    strcmp(view_mode, "agent") != 0) {
                    fprintf(stderr, "Error: --view must be 'both', 'topdown', or 'agent'\n");
                    return 1;
                }
            } else {
                fprintf(stderr, "Error: --view option requires a value (both/topdown/agent)\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--output-topdown") == 0) {
            if (i + 1 < argc) {
                output_topdown = argv[i + 1];
                i++;
            }
        } else if (strcmp(argv[i], "--output-agent") == 0) {
            if (i + 1 < argc) {
                output_agent = argv[i + 1];
                i++;
            }
        } else if (strcmp(argv[i], "--init-steps") == 0) {
            if (i + 1 < argc) {
                init_steps = atoi(argv[i + 1]);
                i++;
                if (init_steps < 0) {
                    init_steps = 0;
                }
            }
        } else if (strcmp(argv[i], "--control-non-vehicles") == 0) {
            control_non_vehicles = 1;
        } else if (strcmp(argv[i], "--pure-self-play") == 0) {
            control_all_agents = 1;
        } else if (strcmp(argv[i], "--num-policy-controlled-agents") == 0) {
            if (i + 1 < argc) {
                policy_agents_per_env = atoi(argv[i + 1]);
                i++;
            }
        } else if (strcmp(argv[i], "--deterministic-selection") == 0) {
            deterministic_selection = 1;
        } else if (strcmp(argv[i], "--num-maps") == 0) {
            if (i + 1 < argc) {
                num_maps = atoi(argv[i + 1]);
                i++;
            }
        } else if (strcmp(argv[i], "--scenario-length") == 0) {
            if (i + 1 < argc) {
                scenario_length_cli = atoi(argv[i + 1]);
                i++;
            }
        }
    }

    eval_gif(map_name, policy_name, model_path, model_name, show_grid, obs_only, lasers, log_trajectories, frame_skip, goal_radius, control_non_vehicles, init_steps, control_all_agents, policy_agents_per_env, deterministic_selection, view_mode, output_topdown, output_agent, num_maps, scenario_length_cli);
    return 0;
}
