// DESKTOP_DRY_RUN: evaluate the controller's history observation on a sensor trace.
#include <iomanip>
#include <iostream>

#include "tita_controller/adapter.hpp"

int main(int argc, char **)
{
  tita::HistoryObservation history(argc == 1);
  tita::Joints q0{0., .8, -1.5, 0., 0., .8, -1.5, 0.};
  tita::Joints dq0{};
  tita::Joints gains{2.8, 2., 2.8, 6., 2.8, 2., 2.8, 6.};
  int reset;
  std::cout << std::setprecision(9);
  while (std::cin >> reset) {
    if (reset) history.reset();
    tita::RobotState state;
    std::array<double, 3> command{};
    std::vector<float> action(8);
    for (auto & v : state.joint_pos) std::cin >> v;
    for (auto & v : state.joint_vel) std::cin >> v;
    for (auto & v : state.quat_wxyz) std::cin >> v;
    for (auto & v : state.ang_vel) std::cin >> v;
    for (auto & v : command) std::cin >> v;
    for (auto & v : action) std::cin >> v;
    for (auto & v : state.pose_command) std::cin >> v;
    if (!std::cin) return 1;
    for (float v : history.build(state, command, action, q0, dq0, gains, gains, 0.)) {
      std::cout << v << ' ';
    }
    std::cout << '\n';
  }
}
