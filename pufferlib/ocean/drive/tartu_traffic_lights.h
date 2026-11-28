#ifndef DRIVE_TARTU_TRAFFIC_LIGHTS_H
#define DRIVE_TARTU_TRAFFIC_LIGHTS_H

// Signal programs for tartu_large_processed.osm. Locations are metres east/north
// of the map origin. Each phase is one color per stop-line ID in column order.
// G = green, R = red. An all-red vehicle phase serves a crossing or side road.
// Left turns sharing a bar with through traffic use that approach's indication.
typedef struct {
    const int *stop_line_ids;
    const char *const *phases;
} TrafficLightPlan;

#define STOP_LINES(...) (const int[]){__VA_ARGS__, 0}
#define PHASES(...) (const char *const[]){__VA_ARGS__, NULL}
static const TrafficLightPlan tartu_traffic_light_plans[] = {
    // (-1727, 202)
    {STOP_LINES(5033318, 5033773, 5033319, 5033320),
     PHASES("GGRR", "RRGG")},
    // (-290, 85)
    {STOP_LINES(5033321, 5033395, 5033394, 5033815),
     PHASES("GGRR", "RRGG")},
    // (235, -930) The NE approach has an upstream stop bar and a second bar at the junction.
    // 5033384 has no road centerline crossing. It extends 5033383 at its right edge.
    {STOP_LINES(5033383, 5033384, 5033812, 5033322, 5033810, 5033811),
     PHASES("GGGRRR", "RRRGGG")},
    // (328, -1015)
    {STOP_LINES(5033813, 5033814, 5033323),
     PHASES("GGR", "RRG")},
    // (56, 279)
    {STOP_LINES(5033324, 5033369, 5033368, 5033370),
     PHASES("GGRR", "RRGG")},
    // (541, 1269) Opposing NNE/SSW left-turn pockets.
    {STOP_LINES(5033327, 5033329, 5033328, 5033334, 5033325, 5033326),
     PHASES("GGRRRR", "RRGGRR", "RRRRGG")},
    // (970, 1947)
    {STOP_LINES(5033330, 5033333, 5033777),
     PHASES("GGR", "RRG")},
    // (516, 216)
    {STOP_LINES(5033331, 5033390, 5033332, 5033391),
     PHASES("GGRR", "RRGG")},
    // (73, -245)
    {STOP_LINES(5033336, 5033337, 5033335),
     PHASES("GGR", "RRG")},
    // (117, -360) Northern crossing.
    {STOP_LINES(5033338, 5033339),
     PHASES("GG", "RR")},
    // (162, -422) Southern T-junction.
    {STOP_LINES(5033341, 5033342, 5033343),
     PHASES("GGR", "RRG")},
    // (78, -737) NW junction.
    {STOP_LINES(5033358, 5033356, 5033355, 5033357),
     PHASES("GGRR", "RRGG")},
    // (157, -823) SE junction. Stage the upstream bars with their inner through/turn lanes.
    {STOP_LINES(5033347, 5033354, 5033348, 5033349, 5033350, 5033351, 5033344, 5033346, 5033450, 5033353, 5033345, 5033352),
     PHASES("GGGRRRRRRRRR", "RGGGGGRRRRRR", "RRRRRRGGGGRR", "RRRRRRRRRRGG")},
    // (-74, -526)
    {STOP_LINES(5033359, 5033382),
     PHASES("GG", "RR")},
    // (-184, -114) Southern fork. The northbound left has its own bar.
    {STOP_LINES(5033361, 5033363, 5033360, 5033362, 5033364),
     PHASES("GGRRR", "GRGRR", "RRRGG")},
    // (-170, -64) Northern fork.
    {STOP_LINES(5033365, 5033366, 5033367),
     PHASES("GGR", "RRG")},
    // (130, 477)
    {STOP_LINES(5033372, 5033377, 5033371, 5033376, 5033373, 5033374, 5033375),
     PHASES("GGRRRRR", "RRGGRRR", "RRRRGGG")},
    // (278, 731)
    {STOP_LINES(5033378, 5033381, 5033380, 5033379),
     PHASES("GGRR", "RGGR", "RRRG")},
    // (-352, -1364)
    {STOP_LINES(5033410, 5033412, 5033389, 5033408, 5033407, 5033409),
     PHASES("GGRRRR", "RRGGRR", "RRRRGG")},
    // (-9, -974) Junction.
    {STOP_LINES(5033396, 5033399, 5033397, 5033398),
     PHASES("GGRR", "RRGG")},
    // (53, -917) Separate divided-road pedestrian crossing to the NE.
    {STOP_LINES(5033400, 5033401),
     PHASES("GG", "RR")},
    // (-195, -1244) Five incoming arms. The southern approach crosses both road axes.
    {STOP_LINES(5033402, 5033406, 5033404, 5033405, 5033403),
     PHASES("GGRRR", "RRGRR", "RRRGR", "RRRRG")},
    // (-537, -1505)
    {STOP_LINES(5033411, 5033413),
     PHASES("GG", "RR")},
    // (-679, -1615)
    {STOP_LINES(5033414, 5033416, 5033415, 5033417),
     PHASES("GGRR", "RRGG")},
    // (-768, -1682) Dedicated turns on both roads.
    {STOP_LINES(5033419, 5033422, 5033418, 5033421, 5033424, 5033420, 5033423),
     PHASES("GGRRRRR", "GRGRRRR", "RRRGGRR", "RRRRRGG")},
    // (-883, -1762)
    {STOP_LINES(5033425, 5033428, 5033427, 5033426),
     PHASES("GGRR", "RGGR", "RRRG")},
    // (-1139, -1967)
    {STOP_LINES(5033429, 5033430),
     PHASES("GG", "RR")},
    // (-1328, -2115)
    {STOP_LINES(5033431, 5033432, 5033433, 5033434),
     PHASES("GGRR", "RRGG")},
    // (-1461, -2208)
    {STOP_LINES(5033435, 5033437, 5033436),
     PHASES("GGR", "RRG")},
    // (-1653, -2363)
    {STOP_LINES(5033439, 5033441, 5033438, 5033440, 5033442, 5033443),
     PHASES("GGRRRR", "RRGGRR", "RRRRGG")},
    // (-2077, -2632)
    {STOP_LINES(5033444, 5033445, 5033446, 5033447),
     PHASES("GGRR", "RRGG")},
    // (-2227, -2766)
    {STOP_LINES(5033448, 5033449),
     PHASES("GG", "RR")},
    // (-448, -1184)
    {STOP_LINES(5033774, 5033775, 5033776),
     PHASES("GGR", "RRG")},
    // (81, -1074)
    {STOP_LINES(5033882, 5033885, 5033790),
     PHASES("GGR", "RRG")},
    // (-120, -383)
    {STOP_LINES(5033927, 5033928, 5033799),
     PHASES("GGR", "RRG")},
    // (-1446, -868)
    {STOP_LINES(5033853, 5033855, 5033854, 5033856),
     PHASES("GGRR", "RRGG")},
    // (545, -1262)
    {STOP_LINES(5033883, 5034202, 5033881, 5033884),
     PHASES("GGRR", "RRGG")},
    // (-2100, -1693)
    {STOP_LINES(5033889, 5033909, 5033887, 5033888, 5033890),
     PHASES("GGRRR", "RGGRR", "RRRGG")},
    // (825, -715)
    {STOP_LINES(5033901, 5033902, 5033903),
     PHASES("GGR", "RRG")},
    // (1464, -855)
    {STOP_LINES(5033931, 5033933, 5033932, 5033934),
     PHASES("GGRR", "RRGG")},
    // (1610, -498) Separate turn pockets on three arms.
    {STOP_LINES(5033936, 5033939, 5033935, 5033938, 5033941, 5033937, 5033940),
     PHASES("GGRRRRR", "GRGRRRR", "RRRGGRR", "RRRRRGG")},
    // (2150, -589)
    {STOP_LINES(5033942, 5033947, 5033943, 5033948),
     PHASES("GGRR", "RRGG")},
    // (921, -60)
    {STOP_LINES(5033949, 5033961, 5033944, 5033945, 5033946),
     PHASES("GGRRR", "RGGRR", "RRRGG")},
    // (1563, -1335) The two oblique side-road turns cross each other.
    {STOP_LINES(5033951, 5033952, 5033955, 5033950, 5033954, 5033953, 5033956),
     PHASES("GGGRRRR", "RRRGGRR", "RRRRRGR", "RRRRRRG")},
    // (1766, -1435)
    {STOP_LINES(5033957, 5033960, 5033959, 5033958),
     PHASES("GGRR", "RGGR", "RRRG")},
    // (2054, -1501)
    {STOP_LINES(5033968, 5033969),
     PHASES("GG", "RR")},
    // (2164, -1536)
    {STOP_LINES(5033970, 5033971, 5033972, 5033973),
     PHASES("GGRR", "RGGR", "RRRG")},
    // (2300, -1616) Junction.
    {STOP_LINES(5033975, 5033978, 5033974, 5033977, 5033976, 5033979),
     PHASES("GGRRRR", "RRGGRR", "RRRRGG")},
    // (2326, -1568) Pedestrian crossing north of the junction.
    {STOP_LINES(5034014, 5034015),
     PHASES("GG", "RR")},
    // (2390, -1724)
    {STOP_LINES(5034010, 5034011),
     PHASES("GG", "RR")},
    // (2440, -1835)
    {STOP_LINES(5034012, 5034013),
     PHASES("GG", "RR")},
    // (2555, -1083)
    {STOP_LINES(5034016, 5034017),
     PHASES("GG", "RR")},
    // (2597, -990)
    {STOP_LINES(5034018, 5034019),
     PHASES("GG", "RR")},
    // (-317, 783)
    {STOP_LINES(5034020, 5034021, 5034022, 5034023),
     PHASES("GGRR", "RRGG")},
    // (-496, 913)
    {STOP_LINES(5034024, 5034026, 5034025),
     PHASES("GGR", "RRG")},
    // (-983, 1455)
    {STOP_LINES(5034029, 5034030, 5034028, 5034027),
     PHASES("GGRR", "GRGR", "RRRG")},
    // (-1039, 1750) Turn into the loop across the northbound lane.
    {STOP_LINES(5034031, 5034032, 5034033),
     PHASES("GGR", "RRG")},
    // (-1038, 1893)
    {STOP_LINES(5034034, 5034035),
     PHASES("GG", "RR")},
    // (-269, -1568)
    {STOP_LINES(5034107, 5034108),
     PHASES("GG", "RR")},
    // (-302, -2011)
    {STOP_LINES(5034109, 5034110),
     PHASES("GG", "RR")},
    // (-295, -2110) Dedicated NW branch crosses the southbound path.
    {STOP_LINES(5034111, 5034113, 5034112),
     PHASES("GGR", "RRG")},
    // (-294, -2222)
    {STOP_LINES(5034114, 5034115),
     PHASES("GG", "RR")},
    // (-477, -3820)
    {STOP_LINES(5034116, 5034117),
     PHASES("GG", "RR")},
    // (-603, -4148)
    {STOP_LINES(5034118, 5034120, 5034119),
     PHASES("GGR", "RRG")},
    // (-287, -3337) Western crossroads, with turn pockets on all four arms.
    {STOP_LINES(5034121, 5034124, 5034125, 5034135, 5034122, 5034126, 5034123, 5034127),
     PHASES("GGRRRRRR", "RRGGRRRR", "RRRRGGRR", "RRRRRRGG")},
    // (-211, -3334) Eastern T-junction across the median.
    {STOP_LINES(5034136, 5034139, 5034138),
     PHASES("GGR", "RRG")},
    // (837, -3340)
    {STOP_LINES(5034142, 5034144, 5034141, 5034143, 5034137, 5034140),
     PHASES("GGRRRR", "RRGGRR", "RRRRGG")},
    // (-97, -4721) Side-road approaches have no mapped signal bars.
    {STOP_LINES(5034146, 5034148, 5034145, 5034147),
     PHASES("GGRR", "RRGG", "RRRR")},
    // (272, -4726) Side-road approaches have no mapped signal bars.
    {STOP_LINES(5034150, 5034152, 5034149, 5034151),
     PHASES("GGRR", "RRGG", "RRRR")},
    // (678, -1412) Turn into the loop across the southeastbound lanes.
    {STOP_LINES(5034197, 5034199, 5034198),
     PHASES("GGR", "RRG")},
    // (804, -1605) Opposing carriageways bend through the pedestrian crossing.
    {STOP_LINES(5034200, 5034201),
     PHASES("GG", "RR")},
    // (808, -2302)
    {STOP_LINES(5034203, 5034206, 5034205, 5034204, 5034207),
     PHASES("GGRRR", "RGGRR", "RRRGG")},
};
#undef PHASES
#undef STOP_LINES

#endif
