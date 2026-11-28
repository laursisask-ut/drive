#ifndef PUFFER_DRIVE_RULE_POLICY_H
#define PUFFER_DRIVE_RULE_POLICY_H

typedef struct {
    float x, y, station, limit, control;
    int flags, crosswalk;
} RulePoint;

static RulePoint rule_point(const Entity* ego, int index) {
    const float* row = ego->rule_path + 7 * index;
    return (RulePoint){row[0], row[1], row[2], row[3], row[4], (int)row[5], (int)row[6]};
}

#include "rule_conflicts.h"

static float rule_braking_speed(float range, float object_speed, float margin) {
    float space = range - fmaxf(margin, 1.6f * fabsf(object_speed));
    return fmaxf(0, fminf(object_speed, 0) + sqrtf(fmaxf(0, object_speed*object_speed + 2*space)));
}

static float rule_station(Entity* ego) {
    float closest = INFINITY;
    int start = ego->rule_segment, best = start;
    float station = rule_point(ego, start).station;
    for (int index = start; index < ego->rule_count-1 && index <= start+6; index++) {
        RulePoint first = rule_point(ego, index), last = rule_point(ego, index+1);
        float dx = last.x-first.x, dy = last.y-first.y;
        float ratio = clip(((ego->x-first.x)*dx + (ego->y-first.y)*dy) / fmaxf(.0001f, dx*dx+dy*dy), 0, 1);
        float error_x = first.x + ratio*dx - ego->x, error_y = first.y + ratio*dy - ego->y;
        float error = error_x*error_x + error_y*error_y;
        if (error <= closest) {
            best = index; closest = error; station = first.station + ratio*(last.station-first.station);
        }
    }
    ego->rule_segment = best;
    return station;
}

typedef struct {
    float x, y, dx, dy, length, ahead;
    int flags;
} RuleSegment;

static int rule_approaches_crosswalk(const Entity* other, const RuleSegment* corridor, int count,
                                     float station, float half_width) {
    float distance_sq=INFINITY, toward=0;
    for (int index=0;index<count;index++) {
        RuleSegment seg=corridor[index];
        if (seg.ahead>station+12 || seg.ahead+seg.length<station-4) continue;
        float along=clip((other->x-seg.x)*seg.dx+(other->y-seg.y)*seg.dy,0,seg.length);
        float dx=seg.x+along*seg.dx-other->x, dy=seg.y+along*seg.dy-other->y;
        if (dx*dx+dy*dy<distance_sq) {
            distance_sq=dx*dx+dy*dy;
            float side=seg.dx*(other->y-seg.y)-seg.dy*(other->x-seg.x);
            toward=-copysignf(1,side)*(seg.dx*other->vy-seg.dy*other->vx);
        }
    }
    float radius=half_width+.5f*other->width+.25f, speed=hypotf(other->vx,other->vy);
    return distance_sq<=radius*radius || (speed>.1f && toward>.5f*speed);
}

static void rule_plan(Drive* env, Entity* ego, const ActorObservationGrid* grid, float elapsed) {
    float speed = hypotf(ego->vx, ego->vy), station = rule_station(ego);
    float front = .5f*ego->length, half_width = .5f*ego->width;
    float lookahead = fmaxf(5, 1.2f*speed), goal = rule_point(ego, ego->rule_count-1).station - station;
    float target = fminf(ego->max_speed, rule_braking_speed(goal, 0, .1f));
    RuleGate gates[48];
    int gate_count=0, manual_index=-1;
    float manual_gap=INFINITY;
    ego->rule_confirm_left=fmaxf(0,ego->rule_confirm_left-elapsed);
    RulePoint aim = rule_point(ego, ego->rule_count-1);
    RuleSegment corridor[32];
    int count = 0;
    float horizon = fminf(78, fmaxf(38, speed*4 + front));
    RulePoint anchor = rule_point(ego, ego->rule_segment);
    RulePoint previous = rule_point(ego, ego->rule_segment);
    for (int index = ego->rule_segment; index < ego->rule_count; index++) {
        RulePoint point = rule_point(ego, index);
        float ahead = point.station-station, gap = ahead-front;
        if (ahead > horizon+5) break;
        if (previous.station < station+lookahead && ahead >= lookahead) {
            float ratio = (station+lookahead-previous.station)/(point.station-previous.station);
            aim.x = previous.x+ratio*(point.x-previous.x); aim.y = previous.y+ratio*(point.y-previous.y);
        }
        if (ahead >= -2) target = fminf(target, sqrtf(point.limit*point.limit + 2*fmaxf(0, ahead)));
        if ((point.flags & RULE_BOUNDARY) && gap>=-.25f)
            target=fminf(target,rule_braking_speed(gap,0,1));
        if (point.crosswalk && gap>=-front && gate_count<48 &&
            (index==ego->rule_segment || previous.crosswalk!=point.crosswalk))
            gates[gate_count++]=(RuleGate){CROSSWALK,point.crosswalk-1,gap,0};
        int code = (int)point.control;
        if (code && gap >= -.25f) {
            const StaticRoadEntity* road = &env->static_road_entities[abs(code)-1];
            int kind = effective_road_type(env, road);
            if (kind == TRAFFIC_LIGHT_STOP_LINE) {
                int color = road_traffic_light_color(env, road);
                if (color == TRAFFIC_LIGHT_RED || (color == TRAFFIC_LIGHT_YELLOW && speed*speed < 6*fmaxf(0,gap)))
                    target = fminf(target, rule_braking_speed(gap, 0, 2));
            } else if (kind == STOP_SIGN || kind == RIGHT_HAND_STOP_LINE) {
                if (gate_count<48) gates[gate_count++]=(RuleGate){kind,abs(code)-1,gap,0};
                target = fminf(target, sqrtf(.25f*point.limit*point.limit + 2*fmaxf(0,gap)));
                if (road->rule_manual && manual_index<0) { manual_index=index; manual_gap=gap; }
                if (code < 0 && ego->rule_served != index) {
                    if (gap <= 2 && speed < .12f) ego->rule_served = index;
                    else target = fminf(target, rule_braking_speed(gap, 0, 1));
                }
            }
        }
        if (point.flags & RULE_RIGHT) for (int gate=0;gate<gate_count;gate++)
            if (gap-gates[gate].gap<=15) gates[gate].right_turn=1;
        if (index > ego->rule_segment && (point.station >= anchor.station+3.5f || point.flags!=anchor.flags || index==ego->rule_count-1) && count<32) {
            float dx=point.x-anchor.x, dy=point.y-anchor.y, len=hypotf(dx,dy);
            if (len > .01f) {
                corridor[count++] = (RuleSegment){anchor.x,anchor.y,dx/len,dy/len,len,anchor.station-station,anchor.flags};
                if (count >= 2) {
                    RuleSegment curr = corridor[count-1], prev = corridor[count-2];
                    float curvature = 2*fabsf(prev.dx*curr.dy-prev.dy*curr.dx)/(prev.length+curr.length);
                    target = fminf(target,sqrtf(1.5f/fmaxf(.001f,curvature)+2*fmaxf(0,curr.ahead-front)));
                }
                anchor=point;
            }
        }
        previous = point;
    }
    float dx=aim.x-ego->x, dy=aim.y-ego->y;
    float curvature=2*(ego->heading_x*dy-ego->heading_y*dx)/fmaxf(1, dx*dx+dy*dy);
    ego->rule_steer=atanf(ego->wheelbase*curvature);
    target=fminf(target,sqrtf(1.5f/fmaxf(.001f,fabsf(curvature))));

    int partners[MAX_AGENTS];
    int nearby=nearby_observation_actors(env,grid,ego,partners);
    float radius=actor_detection_distance(ego);
    for (int rank=0; rank<nearby; rank++) {
        const Entity* other=&env->entities[partners[rank]];
        float rx=other->x-ego->x, ry=other->y-ego->y;
        if (other==ego || other->respawn_timestep!=-1 || rx*rx+ry*ry>radius*radius) continue;
        if (rx*ego->heading_x+ry*ego->heading_y>-.25f*ego->length &&
            rule_imminent_contact(ego,other,fminf(2.2f,.45f+speed/5))) target=0;
        int vulnerable=other->rule_actor_kind==RULE_VRU || other->type==PEDESTRIAN || other->type==CYCLIST;
        RuleForecast paths[3];
        int predictions=rule_forecast(other,paths);
        for (int gate=0;gate<gate_count;gate++) {
            RuleGate control=gates[gate];
            const StaticRoadEntity* road=&env->static_road_entities[control.road];
            if (!road->rule_zone_count) continue;
            if (control.kind==CROSSWALK) {
                if (!vulnerable || !rule_approaches_crosswalk(other,corridor,count,control.gap+front,half_width)) continue;
                for (int pred=0;pred<predictions;pred++) {
                    if (rule_zone_hit(road->rule_zones,paths[pred],.5f*other->width)) {
                        target=fminf(target,rule_braking_speed(control.gap,0,4)); break;
                    }
                }
            } else if (!(control.kind==RIGHT_HAND_STOP_LINE && control.right_turn) &&
                       rule_priority_zone(road,other,paths,predictions)) {
                target=fminf(target,rule_braking_speed(control.gap,0,1));
            }
        }
        for (int index=0; index<count; index++) {
            RuleSegment seg=corridor[index];
            float ox=other->x-seg.x, oy=other->y-seg.y;
            float along=ox*seg.dx+oy*seg.dy, side=seg.dx*oy-seg.dy*ox;
            float forward=other->vx*seg.dx+other->vy*seg.dy, across=seg.dx*other->vy-seg.dy*other->vx;
            float alignment=fabsf(other->heading_x*seg.dx+other->heading_y*seg.dy);
            float transverse=fabsf(seg.dx*other->heading_y-seg.dy*other->heading_x);
            float body=.5f*(alignment*other->length+transverse*other->width);
            float width=half_width+.5f*(transverse*other->length+alignment*other->width)+.25f;
            float gap=seg.ahead+along-front-body;
            if (along>=0 && along<=seg.length && fabsf(side)<width && seg.ahead+along>0) {
                target=fminf(target,rule_braking_speed(gap,forward,4));
                if (gap<.5f && forward<speed) target=fminf(target,fmaxf(0,forward));
            }
            for (int pred=0;pred<predictions;pred++) {
                RuleForecast path=paths[pred];
                across=seg.dx*path.vy-seg.dy*path.vx;
                if (fabsf(across)<.15f) continue;
                float px=path.x-seg.x, py=path.y-seg.y;
                float time=-(seg.dx*py-seg.dy*px)/across;
                float occupy=width/fabsf(across);
                if (time+occupy<0 || time-occupy>path.duration) continue;
                float at=px*seg.dx+py*seg.dy+(path.vx*seg.dx+path.vy*seg.dy)*clip(time,0,path.duration);
                if (at<-.01f || at>seg.length+.01f) continue;
                float conflict=seg.ahead+at-front;
                if (conflict < -ego->length) continue;
                float enter=path.begin+time-occupy, leave=path.begin+time+occupy;
                float arrive=sqrtf(speed*speed+2*fmaxf(0,conflict-body))-speed;
                if (leave+1<arrive || enter>6) continue;
                float clear=(conflict+ego->length+body)/fmaxf(.5f,fminf(speed,target));
                int priority=0;
                for (int gate=gate_count-1;gate>=0;gate--) {
                    RuleGate control=gates[gate];
                    if (control.kind==CROSSWALK || control.gap>conflict+3) continue;
                    if (conflict-control.gap<=40 && (control.kind!=RIGHT_HAND_STOP_LINE || across>0) && enter<=clear+2) {
                        target=fminf(target,rule_braking_speed(control.gap,0,1)); priority=1;
                    }
                    break;
                }
                if (priority) continue;
                int give_way=(seg.flags & RULE_NON_PRIORITY) && ((seg.flags & RULE_LEFT) || across>0);
                int predicted_collision=enter<=clear+1 && leave+1>=arrive && arrive<2;
                if ((enter<=clear+2 && (vulnerable || give_way || other->rule_actor_kind==RULE_BUS)) || predicted_collision)
                    target=fminf(target,rule_braking_speed(conflict-body,0,4));
            }
        }
    }
    if (manual_index!=ego->rule_manual_index) ego->rule_manual_wait=0;
    ego->rule_manual_index=manual_index;
    if (manual_index>=0 && !(ego->rule_confirmed_index==manual_index && ego->rule_confirm_left>0)) {
        if (manual_gap<=2 && speed<.12f && target>.12f) ego->rule_manual_wait+=elapsed;
        else ego->rule_manual_wait=0;
        if (!env->rule_external_confirm && ego->rule_manual_wait>=1) {
            ego->rule_confirmed_index=manual_index; ego->rule_confirm_left=15; ego->rule_manual_wait=0;
        } else target=fminf(target,rule_braking_speed(manual_gap,0,1));
    }
    ego->rule_speed=target;
}

static void plan_rule_traffic(Drive* env, float elapsed) {
    ActorObservationGrid grid={0};
    build_actor_observation_grid(env,&grid);
    for (int index=0; index<env->rule_vehicle_count; index++)
        rule_plan(env,&env->entities[env->rule_indices[index]],&grid,elapsed);
    free_actor_observation_grid(&grid);
}

static void initialize_rule_speeds(Drive* env) {
    for (int pass=0;pass<2;pass++) {
        plan_rule_traffic(env,0);
        for (int index=0;index<env->rule_vehicle_count;index++) {
            Entity* ego=&env->entities[env->rule_indices[index]];
            float speed=hypotf(ego->vx,ego->vy);
            float ratio=fminf(1,ego->rule_speed/fmaxf(.001f,speed));
            ego->vx*=ratio; ego->vy*=ratio;
        }
    }
}

static void step_rule_traffic(Drive* env) {
    plan_rule_traffic(env,env->dt);
    for (int index=0; index<env->rule_vehicle_count; index++) {
        Entity* ego=&env->entities[env->rule_indices[index]];
        float old_speed=hypotf(ego->vx,ego->vy);
        float speed=old_speed+clip(ego->rule_speed-old_speed,-5*env->dt,env->dt);
        float desired=clip(ego->rule_steer,-.667f,.667f);
        ego->steering_angle+=clip(desired-ego->steering_angle,-.33f*env->dt,.33f*env->dt);
        float tangent=tanf(ego->steering_angle), beta=atanf(.5f*tangent);
        ego->prev_x=ego->x; ego->prev_y=ego->y;
        ego->vx=speed*cosf(ego->heading+beta); ego->vy=speed*sinf(ego->heading+beta);
        ego->x+=ego->vx*env->dt; ego->y+=ego->vy*env->dt;
        ego->heading=normalize_heading(ego->heading+speed*cosf(beta)*tangent*env->dt/ego->wheelbase);
        ego->heading_x=cosf(ego->heading); ego->heading_y=sinf(ego->heading);
    }
}
#endif
