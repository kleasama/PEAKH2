// Triangle meshes.
#pragma once
#include <array>
#include <vector>

namespace ph2 {

struct Mesh {
  std::vector<double> v;  // 3 x vertices, in m; neighbour triangles share them
  std::vector<int> t;     // 3 x triangles, normal by the right-hand rule
};
Mesh icosphere(int divisions, std::array<double, 3> semi_axes);  // 20 divisions^2 triangles, normals outwards
Mesh plate(int nx, int ny, double lx, double ly);                // z = 0, normal +z
Mesh box(int divisions);                                         // unit cube, 12 divisions^2 triangles, outwards

}  // namespace ph2
