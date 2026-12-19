#ifndef DRIVE_TARTU_TRAFFIC_LIGHTS_H
#define DRIVE_TARTU_TRAFFIC_LIGHTS_H

// Signal programs for tartu_large_processed.osm. Junction comments use metres
// east/north of the map origin. Legacy binaries lack crosswalk IDs, so keep
// the centre of each footprint's bounding box in simulator coordinates too.
typedef struct {
    int lanelet_id;
    float x, y;
    unsigned straight; // Stop-line columns that cross here before any turn.
} SignalCrosswalk;

typedef struct {
    const char *stop_lines;
    const char *crosswalks;
} TrafficLightPhase;

typedef struct {
    const int *stop_line_ids;
    const SignalCrosswalk *crosswalks;
    const TrafficLightPhase *phases;
} TrafficLightPlan;

// Each phase lists vehicle and pedestrian colors in their respective column
// orders. G allows passage and R forbids it. The map has no pedestrian timing
// data. A green vehicle approach holds a crossing red if it goes straight
// across it, including on the way into a turn. A crossing reached only after
// turning, or by no traffic in this phase, stays green. Uncontrolled slip
// roads are omitted.
// BAR(i) refers to zero-based STOP_LINES column i. A recording can give
// these bars independent colors, even when a normal phase groups them.
#define BAR(i) (1u << (i))
#define STOP_LINES(...) (const int[]){__VA_ARGS__, 0}
#define CROSSWALKS(...) (const SignalCrosswalk[]){__VA_ARGS__, {0}}
#define PHASES(...) (const TrafficLightPhase[]){__VA_ARGS__, {NULL, NULL}}
static const TrafficLightPlan tartu_traffic_light_plans[] = {
    // (-1727, 202)
    {STOP_LINES(5033318, 5033773, 5033319, 5033320),
     CROSSWALKS({70667, 1717.02f, -208.51f, BAR(2)|BAR(3)}, {70766, 1743.24f, -187.29f, BAR(2)|BAR(3)},
                {70097, 1715.79f, -192.31f, BAR(0)|BAR(1)}),
     PHASES({"GGRR", "GGR"}, {"RRGG", "RRG"})},
    // (-290, 85)
    {STOP_LINES(5033321, 5033395, 5033394, 5033815),
     CROSSWALKS({71261, 282.27f, -89.07f, BAR(2)|BAR(3)}, {71260, 281.98f, -76.38f, BAR(0)|BAR(1)},
                {71286, 301.94f, -98.11f, BAR(0)|BAR(1)}),
     PHASES({"GGRR", "GRR"}, {"RRGG", "RGG"})},
    // (235, -930) The NE approach has an upstream stop bar and a second bar at the junction.
    // 5033384 has no road centerline crossing. It extends 5033383 at its right edge.
    {STOP_LINES(5033383, 5033384, 5033812, 5033322, 5033810, 5033811),
     CROSSWALKS({70491, -259.11f, 907.80f, BAR(3)}, {70617, -229.76f, 937.04f, BAR(3)|BAR(4)|BAR(5)},
                {70983, -250.42f, 936.37f, BAR(0)}, {71037, -258.72f, 928.86f, BAR(2)}),
     PHASES({"GGGRRR", "GGRR"}, {"RRRGGG", "RRGG"})},
    // (328, -1015)
    {STOP_LINES(5033813, 5033814, 5033323),
     CROSSWALKS({70088, -339.54f, 999.91f, 0}, {70038, -339.22f, 1018.86f, BAR(1)},
                {71038, -330.93f, 1025.74f, BAR(0)}),
     PHASES({"GGR", "GRR"}, {"RRG", "GGG"})},
    // (56, 279)
    {STOP_LINES(5033324, 5033369, 5033368, 5033370),
     CROSSWALKS({70235, -57.84f, -287.26f, BAR(2)|BAR(3)}, {70049, -50.44f, -283.78f, BAR(0)|BAR(1)},
                {70634, -62.04f, -272.68f, BAR(0)|BAR(1)}),
     PHASES({"GGRR", "GRR"}, {"RRGG", "RGG"})},
    // (541, 1269) Opposing NNE/SSW left-turn pockets.
    {STOP_LINES(5033327, 5033329, 5033328, 5033334, 5033325, 5033326),
     CROSSWALKS({70280, -530.78f, -1277.83f, BAR(4)|BAR(5)}, {70764, -553.43f, -1262.63f, BAR(4)},
                {71146, -548.38f, -1255.45f, BAR(5)}, {71138, -552.76f, -1280.52f, BAR(1)},
                {71157, -530.23f, -1258.04f, BAR(0)}, {70940, -543.34f, -1282.98f, BAR(0)|BAR(3)},
                {71145, -538.04f, -1254.21f, BAR(1)|BAR(2)}),
     PHASES({"GGRRRR", "GGGRRRR"}, {"RRGGRR", "GGGGGRR"}, {"RRRRGG", "RRRGGGG"})},
    // (970, 1947) No mapped crosswalks.
    {STOP_LINES(5033330, 5033333, 5033777),
     NULL,
     PHASES({"GGR", ""}, {"RRG", ""})},
    // (516, 216)
    {STOP_LINES(5033331, 5033390, 5033332, 5033391),
     CROSSWALKS({70136, -522.29f, -211.30f, BAR(2)|BAR(3)}, {70746, -510.00f, -220.11f, BAR(2)|BAR(3)},
                {70071, -521.50f, -223.38f, BAR(0)|BAR(1)}, {70989, -506.02f, -206.46f, BAR(0)|BAR(1)}),
     PHASES({"GGRR", "GGRR"}, {"RRGG", "RRGG"})},
    // (73, -245)
    {STOP_LINES(5033336, 5033337, 5033335),
     CROSSWALKS({70906, -80.81f, 241.82f, BAR(2)}, {70645, -68.32f, 238.33f, BAR(1)},
                {71022, -60.63f, 244.46f, BAR(0)}),
     PHASES({"GGR", "GRR"}, {"RRG", "RGG"})},
    // (117, -360) Northern crossing.
    {STOP_LINES(5033338, 5033339),
     CROSSWALKS({70527, -107.61f, 360.96f, BAR(0)}, {70712, -119.96f, 353.43f, BAR(1)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (162, -422) Southern T-junction.
    {STOP_LINES(5033341, 5033342, 5033343),
     CROSSWALKS({70399, -171.26f, 415.96f, BAR(2)}, {70469, -137.35f, 427.08f, BAR(0)},
                {70505, -160.47f, 413.98f, BAR(1)}),
     PHASES({"GGR", "GRR"}, {"RRG", "RGG"})},
    // (78, -737) NW junction.
    {STOP_LINES(5033358, 5033356, 5033355, 5033357),
     CROSSWALKS({70988, -89.38f, 721.94f, BAR(3)}, {71397, -63.28f, 745.53f, BAR(3)},
                {71398, -70.66f, 753.68f, BAR(2)}, {71033, -95.13f, 727.99f, 0},
                {70293, -62.58f, 728.10f, BAR(0)}, {71032, -71.14f, 720.74f, BAR(1)}),
     PHASES({"GGRR", "GGGGRR"}, {"RRGG", "RRRGGG"})},
    // (157, -823) SE junction. Stage the upstream bars with their inner through/turn lanes.
    {STOP_LINES(5033347, 5033354, 5033348, 5033349, 5033350, 5033351, 5033344, 5033346, 5033450, 5033353, 5033345, 5033352),
     CROSSWALKS({70204, -187.09f, 846.68f, BAR(5)}, {70340, -124.75f, 798.44f, BAR(1)},
                {71035, -133.75f, 790.21f, BAR(2)|BAR(3)|BAR(5)}, {71036, -177.36f, 855.45f, BAR(0)|BAR(1)}),
     PHASES({"GGGRRRRRRRRR", "GRRR"}, {"RGGGGGRRRRRR", "RRRR"}, {"RRRRRRGGGGRR", "GGGG"}, {"RRRRRRRRRRGG", "GGGG"})},
    // (-74, -526)
    {STOP_LINES(5033359, 5033382),
     CROSSWALKS({71031, 73.60f, 526.16f, BAR(0)|BAR(1)}),
     PHASES({"GG", "R"}, {"RR", "G"})},
    // (-184, -114) Southern fork. The northbound left has its own bar.
    {STOP_LINES(5033361, 5033363, 5033360, 5033362, 5033364),
     CROSSWALKS({70125, 189.00f, 113.94f, BAR(3)}, {70918, 190.33f, 98.40f, BAR(4)},
                {70499, 188.02f, 105.55f, 0}, {70553, 182.30f, 120.23f, BAR(1)},
                {71025, 174.33f, 120.39f, BAR(0)|BAR(2)}),
     PHASES({"GGRRR", "GGGRR"}, {"GRGRR", "GGGGR"}, {"RRRGG", "RRGGG"})},
    // (-170, -64) Northern fork.
    {STOP_LINES(5033365, 5033366, 5033367),
     CROSSWALKS({70211, 178.89f, 62.59f, BAR(2)}, {70696, 174.05f, 58.23f, 0}),
     PHASES({"GGR", "GG"}, {"RRG", "RG"})},
    // (130, 477)
    {STOP_LINES(5033372, 5033377, 5033371, 5033376, 5033373, 5033374, 5033375),
     CROSSWALKS({70432, -141.61f, -468.89f, BAR(4)|BAR(5)}, {71074, -120.07f, -484.23f, BAR(4)|BAR(5)|BAR(6)},
                {70776, -137.87f, -487.73f, BAR(0)|BAR(1)|BAR(3)}, {70958, -126.66f, -463.90f, BAR(0)|BAR(1)|BAR(2)}),
     PHASES({"GGRRRRR", "GGRR"}, {"RRGGRRR", "GGRR"}, {"RRRRGGG", "RRGG"})},
    // (278, 731)
    {STOP_LINES(5033378, 5033381, 5033380, 5033379),
     CROSSWALKS({70127, -273.97f, -744.24f, BAR(3)}, {70702, -271.69f, -722.62f, BAR(0)},
                {71155, -280.89f, -717.07f, BAR(1)|BAR(2)}),
     PHASES({"GGRR", "GRR"}, {"RGGR", "GGR"}, {"RRRG", "RGG"})},
    // (-352, -1364)
    {STOP_LINES(5033410, 5033412, 5033389, 5033408, 5033407, 5033409),
     CROSSWALKS({70507, 358.04f, 1350.31f, BAR(4)|BAR(5)}, {70979, 345.89f, 1379.36f, BAR(4)|BAR(5)},
                {71098, 335.10f, 1359.49f, BAR(1)}, {70970, 342.92f, 1350.53f, BAR(0)|BAR(2)}),
     PHASES({"GGRRRR", "GGRR"}, {"RRGGRR", "GGGR"}, {"RRRRGG", "RRGG"})},
    // (-9, -974) Junction.
    {STOP_LINES(5033396, 5033399, 5033397, 5033398),
     CROSSWALKS({70725, 21.51f, 962.53f, BAR(2)|BAR(3)}, {70842, -0.92f, 986.18f, BAR(2)|BAR(3)},
                {70731, 19.87f, 980.84f, BAR(0)}, {70793, 10.46f, 987.02f, BAR(1)}),
     PHASES({"GGRR", "GGRR"}, {"RRGG", "RRGG"})},
    // (53, -917) Separate divided-road pedestrian crossing to the NE.
    {STOP_LINES(5033400, 5033401),
     CROSSWALKS({70389, -47.79f, 912.32f, BAR(0)}, {71034, -57.05f, 922.80f, BAR(1)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (-195, -1244) Five incoming arms. The southern approach crosses both road axes.
    {STOP_LINES(5033402, 5033406, 5033404, 5033405, 5033403),
     CROSSWALKS({70506, 196.31f, 1264.18f, BAR(4)}, {70753, 204.83f, 1225.64f, BAR(2)|BAR(3)},
                {70985, 169.49f, 1249.78f, BAR(2)|BAR(3)}, {70566, 217.13f, 1248.74f, BAR(0)},
                {70870, 211.46f, 1256.19f, BAR(1)}),
     PHASES({"GGRRR", "GGGRR"}, {"RRGRR", "GRRGG"}, {"RRRGR", "GRRGG"}, {"RRRRG", "RGGGG"})},
    // (-537, -1505)
    {STOP_LINES(5033411, 5033413),
     CROSSWALKS({70585, 544.40f, 1504.66f, BAR(0)}, {71078, 539.20f, 1511.48f, BAR(1)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (-679, -1615)
    {STOP_LINES(5033414, 5033416, 5033415, 5033417),
     CROSSWALKS({70147, 684.52f, 1601.62f, BAR(2)}, {71080, 674.77f, 1624.95f, BAR(3)},
                {71079, 670.15f, 1606.14f, BAR(0)|BAR(1)}, {71081, 689.52f, 1622.11f, BAR(0)|BAR(1)}),
     PHASES({"GGRR", "GGRR"}, {"RRGG", "RRGG"})},
    // (-768, -1682) Dedicated turns on both roads.
    {STOP_LINES(5033419, 5033422, 5033418, 5033421, 5033424, 5033420, 5033423),
     CROSSWALKS({71085, 754.08f, 1697.24f, BAR(4)|BAR(6)}, {71086, 787.36f, 1672.13f, BAR(3)|BAR(5)},
                {71084, 762.90f, 1703.79f, BAR(3)}, {71087, 779.93f, 1666.45f, BAR(4)}),
     PHASES({"GGRRRRR", "GGGG"}, {"GRGRRRR", "GGGG"}, {"RRRGGRR", "RRRR"}, {"RRRRRGG", "RRGG"})},
    // (-883, -1762)
    {STOP_LINES(5033425, 5033428, 5033427, 5033426),
     CROSSWALKS({70683, 892.37f, 1755.01f, BAR(3)}, {70422, 869.11f, 1754.04f, BAR(0)},
                {71091, 863.40f, 1761.35f, BAR(1)}),
     PHASES({"GGRR", "GRR"}, {"RGGR", "GGR"}, {"RRRG", "RGG"})},
    // (-1139, -1967)
    {STOP_LINES(5033429, 5033430),
     CROSSWALKS({70980, 1146.70f, 1968.06f, BAR(0)}, {71092, 1141.87f, 1974.61f, BAR(1)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (-1328, -2115)
    {STOP_LINES(5033431, 5033432, 5033433, 5033434),
     CROSSWALKS({70801, 1335.43f, 2104.55f, BAR(2)}, {71090, 1326.00f, 2099.54f, BAR(3)},
                {71093, 1326.32f, 2099.78f, BAR(3)}, {71094, 1325.55f, 2129.11f, BAR(2)|BAR(3)},
                {70741, 1318.35f, 2102.63f, BAR(0)}, {70960, 1339.54f, 2124.06f, BAR(0)|BAR(1)},
                {71088, 1314.64f, 2109.97f, BAR(1)}),
     PHASES({"GGRR", "GGGGRRR"}, {"RRGG", "RRRRGGG"})},
    // (-1461, -2208)
    {STOP_LINES(5033435, 5033437, 5033436),
     CROSSWALKS({70201, 1457.07f, 2202.47f, BAR(2)}, {70542, 1447.41f, 2206.84f, BAR(0)|BAR(1)}),
     PHASES({"GGR", "GR"}, {"RRG", "RG"})},
    // (-1653, -2363)
    {STOP_LINES(5033439, 5033441, 5033438, 5033440, 5033442, 5033443),
     CROSSWALKS({70415, 1660.84f, 2353.09f, BAR(4)|BAR(5)}, {70946, 1644.17f, 2374.30f, BAR(4)|BAR(5)},
                {70626, 1666.33f, 2368.65f, BAR(0)|BAR(1)|BAR(3)}, {70773, 1642.01f, 2356.03f, BAR(0)|BAR(1)|BAR(2)}),
     PHASES({"GGRRRR", "GGRR"}, {"RRGGRR", "GGRR"}, {"RRRRGG", "RRGG"})},
    // (-2077, -2632)
    {STOP_LINES(5033444, 5033445, 5033446, 5033447),
     CROSSWALKS({70767, 2088.46f, 2625.18f, BAR(2)|BAR(3)}, {70887, 2069.89f, 2640.25f, BAR(2)|BAR(3)},
                {70899, 2071.89f, 2622.52f, BAR(0)}, {71095, 2066.94f, 2629.80f, BAR(1)}),
     PHASES({"GGRR", "GGRR"}, {"RRGG", "RRGG"})},
    // (-2227, -2766)
    {STOP_LINES(5033448, 5033449),
     CROSSWALKS({70627, 2231.39f, 2775.29f, BAR(1)}, {70778, 2237.09f, 2768.24f, BAR(0)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (-448, -1184)
    {STOP_LINES(5033774, 5033775, 5033776),
     CROSSWALKS({70281, 449.16f, 1184.85f, BAR(2)}, {70309, 438.17f, 1173.87f, BAR(2)},
                {70132, 447.31f, 1172.52f, BAR(0)|BAR(1)}, {70220, 441.34f, 1186.75f, BAR(0)|BAR(1)}),
     PHASES({"GGR", "GGRR"}, {"RRG", "RRGG"})},
    // (81, -1074)
    {STOP_LINES(5033882, 5033885, 5033790),
     CROSSWALKS({70151, -85.40f, 1070.57f, BAR(2)}, {70383, -71.93f, 1072.02f, BAR(0)|BAR(1)},
                {70558, -82.82f, 1084.13f, BAR(0)|BAR(1)}),
     PHASES({"GGR", "GRR"}, {"RRG", "RGG"})},
    // (-120, -383)
    {STOP_LINES(5033927, 5033928, 5033799),
     CROSSWALKS({71519, 114.94f, 388.90f, BAR(0)|BAR(1)}),
     PHASES({"GGR", "R"}, {"RRG", "G"})},
    // (-1446, -868)
    {STOP_LINES(5033853, 5033855, 5033854, 5033856),
     CROSSWALKS({70797, 1434.07f, 863.20f, BAR(2)|BAR(3)}, {70935, 1455.67f, 876.14f, BAR(2)|BAR(3)},
                {70816, 1438.75f, 878.35f, BAR(0)|BAR(1)}, {70859, 1451.29f, 859.93f, BAR(0)|BAR(1)}),
     PHASES({"GGRR", "GGRR"}, {"RRGG", "RRGG"})},
    // (545, -1262)
    {STOP_LINES(5033883, 5034202, 5033881, 5033884),
     CROSSWALKS({70146, -532.36f, 1271.28f, BAR(2)|BAR(3)}, {70366, -555.63f, 1255.72f, BAR(2)|BAR(3)},
                {70270, -538.48f, 1247.10f, BAR(1)}, {71039, -530.65f, 1253.60f, BAR(0)}),
     PHASES({"GGRR", "GGRR"}, {"RRGG", "RRGG"})},
    // (-2100, -1693)
    {STOP_LINES(5033889, 5033909, 5033887, 5033888, 5033890),
     CROSSWALKS({70598, 2113.56f, 1693.80f, BAR(3)|BAR(4)}, {71243, 2089.35f, 1681.41f, BAR(3)|BAR(4)},
                {70679, 2096.22f, 1696.26f, BAR(0)|BAR(1)|BAR(2)}, {71244, 2108.93f, 1682.13f, BAR(0)|BAR(1)}),
     PHASES({"GGRRR", "GGRR"}, {"RGGRR", "GGRR"}, {"RRRGG", "RRGG"})},
    // (825, -715)
    {STOP_LINES(5033901, 5033902, 5033903),
     CROSSWALKS({70371, -836.55f, 726.03f, BAR(1)}, {71202, -831.35f, 730.39f, BAR(0)}),
     PHASES({"GGR", "RR"}, {"RRG", "GG"})},
    // (1464, -855)
    {STOP_LINES(5033931, 5033933, 5033932, 5033934),
     CROSSWALKS({70483, -1476.11f, 858.32f, BAR(2)|BAR(3)}, {70911, -1452.63f, 850.66f, BAR(2)|BAR(3)},
                {71003, -1458.46f, 871.54f, BAR(0)|BAR(1)}, {71004, -1470.05f, 840.53f, BAR(0)|BAR(1)}),
     PHASES({"GGRR", "GGRR"}, {"RRGG", "RRGG"})},
    // (1610, -498) Separate turn pockets on three arms.
    {STOP_LINES(5033936, 5033939, 5033935, 5033938, 5033941, 5033937, 5033940),
     CROSSWALKS({71026, -1630.75f, 494.45f, BAR(4)|BAR(6)}, {71029, -1592.27f, 492.96f, BAR(3)|BAR(5)},
                {70659, -1627.53f, 504.93f, BAR(3)}, {70902, -1595.07f, 483.03f, BAR(4)},
                {70867, -1602.06f, 511.85f, BAR(1)}, {71030, -1606.00f, 476.41f, BAR(1)},
                {71027, -1612.72f, 514.82f, BAR(0)|BAR(2)}, {71028, -1615.30f, 476.84f, BAR(0)}),
     PHASES({"GGRRRRR", "GGGGRRRR"}, {"GRGRRRR", "GGGGGGRR"}, {"RRRGGRR", "RRRRGGGG"}, {"RRRRRGG", "RRGGGGGG"})},
    // (2150, -589)
    {STOP_LINES(5033942, 5033947, 5033943, 5033948),
     CROSSWALKS({70001, -2166.64f, 587.57f, BAR(3)}, {70113, -2165.58f, 595.97f, BAR(2)},
                {71475, -2133.82f, 583.50f, BAR(3)}, {71476, -2133.30f, 590.50f, BAR(2)},
                {70012, -2150.10f, 577.15f, BAR(0)|BAR(1)}, {70376, -2149.77f, 601.00f, BAR(0)|BAR(1)}),
     PHASES({"GGRR", "GGGGRR"}, {"RRGG", "RRRRGG"})},
    // (921, -60)
    {STOP_LINES(5033949, 5033961, 5033944, 5033945, 5033946),
     CROSSWALKS({71449, -941.26f, 56.28f, BAR(3)}, {71450, -935.02f, 51.50f, BAR(4)},
                {71451, -914.28f, 68.47f, BAR(3)|BAR(4)}, {71448, -942.86f, 69.15f, BAR(0)},
                {71452, -915.13f, 48.18f, BAR(0)}, {71446, -910.11f, 54.17f, BAR(1)|BAR(2)},
                {71447, -937.54f, 74.27f, BAR(1)}),
     PHASES({"GGRRR", "GGGRRRR"}, {"RGGRR", "GGGGGRR"}, {"RRRGG", "RRRGGGG"})},
    // (1563, -1335) The two oblique side-road turns cross each other.
    {STOP_LINES(5033951, 5033952, 5033955, 5033950, 5033954, 5033953, 5033956),
     CROSSWALKS({70258, -1576.39f, 1325.10f, BAR(6)}, {70760, -1554.46f, 1344.29f, 0},
                {70997, -1566.18f, 1351.27f, BAR(5)}, {70401, -1542.20f, 1338.35f, BAR(1)},
                {71000, -1556.22f, 1320.49f, BAR(2)}, {70889, -1549.40f, 1331.27f, BAR(0)|BAR(3)}),
     PHASES({"GGGRRRR", "GGGRRR"}, {"RRRGGRR", "GGGGGR"}, {"RRRRRGR", "GGRGGG"}, {"RRRRRRG", "RGGGGG"})},
    // (1766, -1435)
    {STOP_LINES(5033957, 5033960, 5033959, 5033958),
     CROSSWALKS({70850, -1763.97f, 1442.60f, BAR(3)}, {70582, -1757.85f, 1433.15f, BAR(0)},
                {71076, -1760.61f, 1423.37f, BAR(1)}),
     PHASES({"GGRR", "GRR"}, {"RGGR", "GGR"}, {"RRRG", "RGG"})},
    // (2054, -1501)
    {STOP_LINES(5033968, 5033969),
     CROSSWALKS({70092, -2060.39f, 1497.33f, BAR(1)}, {71137, -2057.88f, 1507.73f, BAR(0)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (2164, -1536)
    {STOP_LINES(5033970, 5033971, 5033972, 5033973),
     CROSSWALKS({70238, -2169.23f, 1546.91f, BAR(3)}, {70439, -2159.27f, 1542.32f, 0},
                {70369, -2149.26f, 1529.93f, BAR(0)}, {70757, -2152.29f, 1520.55f, BAR(1)}),
     PHASES({"GGRR", "GGRR"}, {"RGGR", "GGGR"}, {"RRRG", "RGGG"})},
    // (2300, -1616) Junction.
    {STOP_LINES(5033975, 5033978, 5033974, 5033977, 5033976, 5033979),
     CROSSWALKS({70079, -2296.76f, 1631.95f, BAR(4)}, {70128, -2287.45f, 1627.01f, BAR(5)},
                {70386, -2305.02f, 1598.82f, BAR(5)}, {70431, -2313.03f, 1603.31f, BAR(4)},
                {70072, -2308.27f, 1631.07f, BAR(0)}, {70035, -2314.44f, 1623.11f, BAR(1)|BAR(3)}),
     PHASES({"GGRRRR", "GGGGRR"}, {"RRGGRR", "GGGGGR"}, {"RRRRGG", "RRRRGG"})},
    // (2326, -1568) Pedestrian crossing north of the junction.
    {STOP_LINES(5034014, 5034015),
     CROSSWALKS({70873, -2330.57f, 1571.33f, BAR(0)}, {71097, -2320.90f, 1566.31f, BAR(1)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (2390, -1724)
    {STOP_LINES(5034010, 5034011),
     CROSSWALKS({70322, -2389.49f, 1731.24f, BAR(0)}, {71161, -2396.65f, 1728.08f, BAR(1)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (2440, -1835)
    {STOP_LINES(5034012, 5034013),
     CROSSWALKS({70342, -2436.30f, 1836.13f, BAR(0)}, {71162, -2444.02f, 1833.82f, BAR(1)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (2555, -1083)
    {STOP_LINES(5034016, 5034017),
     CROSSWALKS({70650, -2549.94f, 1081.72f, BAR(1)}, {71134, -2558.90f, 1085.97f, BAR(0)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (2597, -990)
    {STOP_LINES(5034018, 5034019),
     CROSSWALKS({70163, -2592.42f, 987.92f, BAR(0)}, {71133, -2601.51f, 991.69f, BAR(1)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (-317, 783)
    {STOP_LINES(5034020, 5034021, 5034022, 5034023),
     CROSSWALKS({71153, 307.59f, -777.51f, BAR(0)|BAR(1)}),
     PHASES({"GGRR", "R"}, {"RRGG", "G"})},
    // (-496, 913)
    {STOP_LINES(5034024, 5034026, 5034025),
     CROSSWALKS({70026, 491.76f, -903.97f, BAR(0)|BAR(1)}),
     PHASES({"GGR", "R"}, {"RRG", "G"})},
    // (-983, 1455)
    {STOP_LINES(5034029, 5034030, 5034028, 5034027),
     CROSSWALKS({70195, 973.30f, -1454.54f, BAR(3)}, {71131, 989.42f, -1457.37f, BAR(0)|BAR(1)|BAR(2)}),
     PHASES({"GGRR", "GR"}, {"GRGR", "GR"}, {"RRRG", "RG"})},
    // (-1039, 1750) Turn into the loop across the northbound lane.
    {STOP_LINES(5034031, 5034032, 5034033),
     CROSSWALKS({71262, 1035.49f, -1732.10f, BAR(0)}, {71263, 1042.76f, -1732.32f, BAR(1)}),
     PHASES({"GGR", "RR"}, {"RRG", "GG"})},
    // (-1038, 1893)
    {STOP_LINES(5034034, 5034035),
     CROSSWALKS({71266, 1041.15f, -1885.52f, BAR(0)}, {71267, 1033.86f, -1885.14f, BAR(1)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (-269, -1568)
    {STOP_LINES(5034107, 5034108),
     CROSSWALKS({70100, 270.71f, 1576.63f, BAR(0)|BAR(1)}),
     PHASES({"GG", "R"}, {"RR", "G"})},
    // (-302, -2011)
    {STOP_LINES(5034109, 5034110),
     CROSSWALKS({71395, 301.96f, 2009.25f, BAR(0)|BAR(1)}),
     PHASES({"GG", "R"}, {"RR", "G"})},
    // (-295, -2110) Dedicated NW branch crosses the southbound path.
    {STOP_LINES(5034111, 5034113, 5034112),
     CROSSWALKS({70074, 306.13f, 2097.14f, 0}, {70972, 297.06f, 2091.01f, BAR(0)|BAR(1)}),
     PHASES({"GGR", "GR"}, {"RRG", "GG"})},
    // (-294, -2222)
    {STOP_LINES(5034114, 5034115),
     CROSSWALKS({70827, 296.40f, 2213.05f, BAR(1)}, {71075, 288.50f, 2212.98f, BAR(0)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (-477, -3820)
    {STOP_LINES(5034116, 5034117),
     CROSSWALKS({70410, 480.94f, 3828.61f, BAR(0)|BAR(1)}, {70472, 473.48f, 3810.08f, BAR(0)|BAR(1)}),
     PHASES({"GG", "RR"}, {"RR", "GG"})},
    // (-603, -4148)
    {STOP_LINES(5034118, 5034120, 5034119),
     CROSSWALKS({70443, 598.73f, 4149.62f, BAR(2)}, {70571, 616.38f, 4155.84f, BAR(0)},
                {70968, 606.81f, 4134.41f, BAR(0)}, {71065, 609.52f, 4158.77f, BAR(1)},
                {71066, 599.92f, 4137.29f, BAR(1)}),
     PHASES({"GGR", "GRRRR"}, {"RRG", "RGGGG"})},
    // (-287, -3337) Western crossroads, with turn pockets on all four arms.
    {STOP_LINES(5034121, 5034124, 5034125, 5034135, 5034122, 5034126, 5034123, 5034127),
     CROSSWALKS({70698, 305.18f, 3344.70f, BAR(5)|BAR(7)}, {70714, 267.43f, 3330.58f, BAR(4)|BAR(6)},
                {70624, 306.41f, 3331.79f, BAR(4)}, {70914, 267.76f, 3344.83f, BAR(5)},
                {70525, 295.65f, 3354.33f, BAR(0)}, {70671, 277.00f, 3319.70f, BAR(1)},
                {70691, 290.72f, 3317.88f, BAR(0)|BAR(3)}, {70961, 284.43f, 3355.63f, BAR(1)|BAR(2)}),
     PHASES({"GGRRRRRR", "GGGGRRRR"}, {"RRGGRRRR", "GGGGGGRR"}, {"RRRRGGRR", "RRRRGGGG"}, {"RRRRRRGG", "RRGGGGGG"})},
    // (-211, -3334) Eastern T-junction across the median.
    {STOP_LINES(5034136, 5034139, 5034138),
     CROSSWALKS({70774, 213.07f, 3340.02f, BAR(2)}, {70559, 201.81f, 3325.54f, BAR(0)|BAR(1)}),
     PHASES({"GGR", "GR"}, {"RRG", "RG"})},
    // (837, -3340)
    {STOP_LINES(5034142, 5034144, 5034141, 5034143, 5034137, 5034140),
     CROSSWALKS({70594, -852.85f, 3338.14f, BAR(4)|BAR(5)}, {70664, -821.72f, 3341.40f, BAR(4)|BAR(5)},
                {70181, -831.31f, 3354.97f, BAR(0)}, {70866, -842.49f, 3325.83f, BAR(1)},
                {70193, -842.76f, 3354.62f, BAR(1)|BAR(3)}, {70573, -831.37f, 3326.45f, BAR(0)|BAR(2)}),
     PHASES({"GGRRRR", "GGRRRR"}, {"RRGGRR", "GGGGRR"}, {"RRRRGG", "RRGGGG"})},
    // (-97, -4721) Side-road approaches have no mapped signal bars.
    {STOP_LINES(5034146, 5034148, 5034145, 5034147),
     CROSSWALKS({70411, 90.46f, 4741.87f, 0}, {70716, 99.65f, 4697.98f, 0},
                {71009, 110.32f, 4709.94f, BAR(1)}, {71047, 109.39f, 4728.88f, BAR(0)|BAR(2)}),
     PHASES({"GGRR", "GGRR"}, {"RRGG", "GGGR"}, {"RRRR", "GGGG"})},
    // (272, -4726) Side-road approaches have no mapped signal bars.
    {STOP_LINES(5034150, 5034152, 5034149, 5034151),
     CROSSWALKS({70412, -273.23f, 4748.48f, 0}, {70848, -273.93f, 4703.79f, 0},
                {70966, -259.90f, 4715.70f, BAR(1)}, {71045, -259.63f, 4734.62f, BAR(0)|BAR(2)}),
     PHASES({"GGRR", "GGRR"}, {"RRGG", "GGGR"}, {"RRRR", "GGGG"})},
    // (678, -1412) Turn into the loop across the southeastbound lanes.
    {STOP_LINES(5034197, 5034199, 5034198),
     CROSSWALKS({71541, -666.99f, 1418.09f, 0}, {71539, -661.47f, 1399.99f, BAR(0)},
                {71540, -668.81f, 1393.91f, BAR(1)}),
     PHASES({"GGR", "GRR"}, {"RRG", "GGG"})},
    // (804, -1605) Each carriageway crosses once before and once after its turn.
    {STOP_LINES(5034200, 5034201),
     CROSSWALKS({70893, -803.19f, 1609.46f, 0}, {71538, -818.42f, 1589.81f, 0},
                {70888, -807.95f, 1617.41f, BAR(1)}, {71537, -808.10f, 1594.59f, BAR(0)}),
     PHASES({"GG", "GGRR"}, {"RR", "GGGG"})},
    // (808, -2302)
    {STOP_LINES(5034203, 5034206, 5034205, 5034204, 5034207),
     CROSSWALKS({70157, -790.22f, 2307.30f, BAR(3)|BAR(4)}, {70189, -824.13f, 2309.00f, BAR(3)},
                {70424, -823.76f, 2302.27f, BAR(4)}, {70166, -815.65f, 2295.27f, BAR(0)},
                {70752, -814.18f, 2320.10f, BAR(0)}, {70120, -800.42f, 2320.37f, BAR(1)},
                {70640, -804.31f, 2292.89f, BAR(1)|BAR(2)}),
     PHASES({"GGRRR", "GGGRRRR"}, {"RGGRR", "GGGGGRR"}, {"RRRGG", "RRRGGGG"})},
};
#undef PHASES
#undef CROSSWALKS
#undef STOP_LINES
#undef BAR

#endif
