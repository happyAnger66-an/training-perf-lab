inline std::vector<Shape> grids() {
    std::vector<Shape> shapes;
    for (int blocks=8;blocks<=64;++blocks)
        if ((24<=blocks && blocks<=48) || blocks%8==0)
            shapes.push_back({128,128*blocks,4096});
    return shapes;
}
