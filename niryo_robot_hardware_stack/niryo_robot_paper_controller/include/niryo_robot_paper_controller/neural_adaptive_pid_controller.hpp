#ifndef NIRYO_ROBOT_PAPER_CONTROLLER_NEURAL_ADAPTIVE_PID_CONTROLLER_HPP
#define NIRYO_ROBOT_PAPER_CONTROLLER_NEURAL_ADAPTIVE_PID_CONTROLLER_HPP

#include <controller_interface/controller.h>
#include <hardware_interface/joint_state_interface.h>
#include <ros/ros.h>
#include <sensor_msgs/JointState.h>
#include <std_msgs/Float64.h>
#include <std_msgs/Float64MultiArray.h>
#include <std_msgs/Int32.h>
#include <ttl_driver/WriteCustomValue.h>
#include <ttl_driver/WritePIDValue.h>
#include <ttl_driver/ReadCustomValue.h>

#include <map>
#include <string>
#include <vector>

namespace niryo_robot_paper_controller
{

struct JointRuntimeState
{
  double e_int{0.0};
  double prev_theta{0.0};
  std::vector<double> w_hat;
  bool mode_configured{false};
};

class NeuralAdaptivePidController : public controller_interface::Controller<hardware_interface::JointStateInterface>
{
public:
  bool init(hardware_interface::JointStateInterface* hw, ros::NodeHandle& nh) override;
  void starting(const ros::Time& time) override;
  void update(const ros::Time& time, const ros::Duration& period) override;
  void stopping(const ros::Time& time) override;

private:
  void desiredCallback(const sensor_msgs::JointState::ConstPtr& msg);
  void pidCallback(const std_msgs::Float64MultiArray::ConstPtr& msg);
  void torqueCallback(const std_msgs::Float64::ConstPtr& msg);
  void positionPdCallback(const std_msgs::Float64::ConstPtr& msg);
  void positionPaperCallback(const std_msgs::Float64::ConstPtr& msg);
  bool configureMotorMode(uint8_t dxl_id);
  bool writeGoalCurrent(uint8_t dxl_id, int32_t current_raw);

  double computeTheta(double e, double e_int, double e_dot) const;
  double computeThetaDot(double theta, double prev_theta, double dt) const;
  double computeKappaD(const std::vector<double>& h, std::vector<double>& w_hat, double theta, double dt) const;
  std::vector<double> computeRbf(const std::vector<double>& z) const;

private:
  ros::NodeHandle nh_;
  ros::Subscriber desired_sub_;
  ros::Subscriber pid_sub_;
  ros::Subscriber torque_sub_;
  ros::Subscriber position_pd_sub_;
  ros::Subscriber position_paper_sub_;
  ros::ServiceClient write_custom_client_;
  ros::ServiceClient write_pid_client_;
  ros::ServiceClient read_custom_client_;
  ros::Publisher present_current_pub_;

  std::vector<std::string> joint_names_;
  std::vector<int> dxl_ids_;
  std::vector<hardware_interface::JointStateHandle> joint_handles_;
  std::map<std::string, size_t> joint_index_;

  std::map<std::string, double> desired_pos_;
  std::map<std::string, double> desired_vel_;
  std::map<std::string, double> desired_acc_;

  std::vector<JointRuntimeState> joint_state_;

  // Controller parameters
  double kappa0_{1.0};
  double kd_{10.0};
  double alpha_{10.0};
  double gamma_{100.0};
  double rho_{0.05};
  double kb_{0.0};
  double c_bound_{1.0};
  bool use_blf_{false};

  // RBF parameters
  int rbf_nodes_{10};
  double rbf_width_{10.0};
  std::vector<std::vector<double>> rbf_centers_;

  // Motor command parameters
  int goal_current_addr_{102};
  int operating_mode_addr_{11};
  int torque_enable_addr_{64};
  int current_limit_{1193};
  double torque_to_current_{1.0};
  bool torque_cmd_is_current_{false};
  double torque_cmd_timeout_{0.2};
  bool enable_current_mode_{true};
  bool enable_pid_write_{true};
  double pid_write_rate_hz_{10.0};
  bool enable_current_read_{true};
  double current_read_rate_hz_{10.0};
  int present_current_addr_{126};
  double pos_cmd_timeout_{0.2};
  double pos_pd_kp_{1.0};
  double pos_pd_kd_{0.1};
  int default_operating_mode_{3};

  // Internal control
  ros::Time last_time_;
  ros::Time last_pid_write_;
  ros::Time last_current_read_;
  std::vector<double> pending_pid_;
  bool pending_pid_valid_{false};
  double pending_torque_{0.0};
  ros::Time pending_torque_time_;
  double pending_pos_pd_{0.0};
  ros::Time pending_pos_pd_time_;
  double pending_pos_paper_{0.0};
  ros::Time pending_pos_paper_time_;
};

}  // namespace niryo_robot_paper_controller

#endif
