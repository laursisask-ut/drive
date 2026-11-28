#ifndef PUFFER_DRIVE_RULE_CONFLICTS_H
#define PUFFER_DRIVE_RULE_CONFLICTS_H

enum { RULE_LEFT=1, RULE_RIGHT=2, RULE_NON_PRIORITY=4, RULE_BOUNDARY=8 };
enum { RULE_VRU=1, RULE_BUS=2 };

static int rule_imminent_contact(const Entity* ego,const Entity* other,float horizon) {
    float rx=other->x-ego->x, ry=other->y-ego->y, vx=other->vx-ego->vx, vy=other->vy-ego->vy;
    if (rx*vx+ry*vy>=0) return 0;
    float earliest=0, latest=horizon;
    float cosine=fabsf(ego->heading_x*other->heading_x+ego->heading_y*other->heading_y);
    float sine=fabsf(ego->heading_x*other->heading_y-ego->heading_y*other->heading_x);
    for (int actor=0;actor<2;actor++) {
        const Entity* base=actor?other:ego;
        const Entity* partner=actor?ego:other;
        for (int lateral=0;lateral<2;lateral++) {
            float axis_x=lateral?-base->heading_y:base->heading_x, axis_y=lateral?base->heading_x:base->heading_y;
            float distance=rx*axis_x+ry*axis_y, closing=vx*axis_x+vy*axis_y;
            float extent=.1f+.5f*(lateral ? base->width+sine*partner->length+cosine*partner->width :
                                            base->length+cosine*partner->length+sine*partner->width);
            if (fabsf(closing)<.0001f) { if (fabsf(distance)>extent) return 0; continue; }
            float first=(-extent-distance)/closing, second=(extent-distance)/closing;
            earliest=fmaxf(earliest,fminf(first,second)); latest=fminf(latest,fmaxf(first,second));
            if (earliest>latest) return 0;
        }
    }
    return latest>.05f;
}

typedef struct { float x, y, vx, vy, begin, duration; } RuleForecast;

static int rule_forecast(const Entity* other, RuleForecast* out) {
    float speed=hypotf(other->vx,other->vy);
    out[0]=(RuleForecast){other->x,other->y,other->vx,other->vy,0,6};
    if (other->rule_count<2 || speed<.5f) return 1;
    int cursor=other->rule_segment;
    RulePoint first=rule_point(other,cursor), next=rule_point(other,cursor+1);
    float length=fmaxf(.01f,next.station-first.station);
    float start=first.station+clip(((other->x-first.x)*(next.x-first.x)+(other->y-first.y)*(next.y-first.y))/length,0,length);
    float xpos=other->x, ypos=other->y;
    for (int prediction=0;prediction<3;prediction++) {
        float station=start+2*(prediction+1)*speed;
        while (cursor<other->rule_count-2 && next.station<station) {
            cursor++; first=next; next=rule_point(other,cursor+1);
        }
        float ratio=clip((station-first.station)/fmaxf(.01f,next.station-first.station),0,1);
        float end_x=first.x+(next.x-first.x)*ratio, end_y=first.y+(next.y-first.y)*ratio;
        out[prediction]=(RuleForecast){xpos,ypos,(end_x-xpos)/2,(end_y-ypos)/2,2*prediction,2};
        xpos=end_x; ypos=end_y;
    }
    return 3;
}

static float rule_point_distance_sq(float xpos,float ypos,float start_x,float start_y,float dx,float dy) {
    float ratio=clip(((xpos-start_x)*dx+(ypos-start_y)*dy)/fmaxf(.000001f,dx*dx+dy*dy),0,1);
    float rx=xpos-start_x-ratio*dx, ry=ypos-start_y-ratio*dy;
    return rx*rx+ry*ry;
}

static int rule_zone_hit(const float* zone, RuleForecast path, float radius) {
    float dx=path.vx*path.duration, dy=path.vy*path.duration, end_x=path.x+dx, end_y=path.y+dy;
    if (fmaxf(path.x,end_x)<zone[1]-radius || fminf(path.x,end_x)>zone[3]+radius ||
        fmaxf(path.y,end_y)<zone[2]-radius || fminf(path.y,end_y)>zone[4]+radius) return 0;
    int count=(int)zone[0], inside=0;
    const float* vertices=zone+7;
    for (int index=0, prev=count-1;index<count;prev=index++) {
        float ax=vertices[2*prev], ay=vertices[2*prev+1], bx=vertices[2*index], by=vertices[2*index+1];
        float ex=bx-ax, ey=by-ay, rx=ax-path.x, ry=ay-path.y, det=dx*ey-dy*ex;
        if ((ay>path.y)!=(by>path.y) && path.x<ax+(path.y-ay)*ex/ey) inside=!inside;
        if (fabsf(det)>.000001f) {
            float along=(rx*ey-ry*ex)/det, side=(rx*dy-ry*dx)/det;
            if (along>=0 && along<=1 && side>=0 && side<=1) return 1;
        }
        float squared=radius*radius;
        if (rule_point_distance_sq(ax,ay,path.x,path.y,dx,dy)<=squared ||
            rule_point_distance_sq(path.x,path.y,ax,ay,ex,ey)<=squared ||
            rule_point_distance_sq(end_x,end_y,ax,ay,ex,ey)<=squared) return 1;
    }
    return inside;
}

typedef struct { int kind, road; float gap; int right_turn; } RuleGate;

static int rule_priority_zone(const StaticRoadEntity* road, const Entity* other,
                              const RuleForecast* paths,int count) {
    const float* zone=road->rule_zones;
    float radius=.5f*other->width, speed=hypotf(other->vx,other->vy);
    RuleForecast body={other->x-.5f*other->length*other->heading_x,other->y-.5f*other->length*other->heading_y,
                       other->length*other->heading_x,other->length*other->heading_y,0,1};
    for (int index=0;index<road->rule_zone_count;index++) {
        if ((speed<=1 || other->heading_x*zone[5]+other->heading_y*zone[6]>.866f) && rule_zone_hit(zone,body,radius)) return 1;
        for (int pred=0;pred<count;pred++) {
            RuleForecast path=paths[pred];
            if (path.vx*zone[5]+path.vy*zone[6]>.866f*hypotf(path.vx,path.vy) && rule_zone_hit(zone,path,radius)) return 1;
        }
        zone+=7+2*(int)zone[0];
    }
    return 0;
}
#endif
