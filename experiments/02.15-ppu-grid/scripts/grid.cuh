// x tiles span N, y tiles span M. Mirror each grid to keep MN and M+N fixed.
inline std::vector<Shape> grids() {
    std::vector<Shape> shapes;
    auto add=[&](int rows,int cols) {
        shapes.push_back({128*rows,128*cols,4096});
        if (rows!=cols) shapes.push_back({128*cols,128*rows,4096});
    };
    for (int blocks: {8,16,24,31,32,33,36,38,39,40,41,44,48,56,64}) add(1,blocks);
    add(2,16); add(4,8);  // 32 blocks
    add(2,20); add(5,8);  // 40 blocks
    add(2,32); add(4,16); add(8,8);  // 64 blocks
    return shapes;
}
