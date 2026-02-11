#include "niryo_robot_paper_controller/neural_adaptive_pid_controller.hpp"

#include <cmath>
#include <limits>

#include <pluginlib/class_list_macros.h>

namespace niryo_robot_paper_controller
{

bool NeuralAdaptivePidController::init(hardware_interface::JointStateInterface* hw, ros::NodeHandle& nh)
{
  nh_ = nh;

  if (!nh_.getParam("joints", joint_names_) || joint_names_.empty())
  {
    ROS_ERROR("NeuralAdaptivePidController: 'joints' parameter is required.");
    return false;
  }

  if (!nh_.getParam("dxl_ids", dxl_ids_) || dxl_ids_.size() != joint_names_.size())
  {
    ROS_ERROR("NeuralAdaptivePidController: 'dxl_ids' must exist and match joints size.");
    return false;
  }

  for (size_t i = 0; i < joint_names_.size(); ++i)
  {
    try
    {
      joint_handles_.push_back(hw->getHandle(joint_names_[i]));
    }
    catch (const hardware_interface::HardwareInterfaceException& ex)
    {
      ROS_ERROR("NeuralAdaptivePidController: Failed to get joint handle for %s: %s",
                joint_names_[i].c_str(), ex.what());
      return false;
    }
    joint_index_[joint_names_[i]] = i;
  }

  nh_.param("kappa0", kappa0_, kappa0_);
  nh_.param("kd", kd_, kd_);
  nh_.param("alpha", alpha_, alpha_);
  nh_.param("gamma", gamma_, gamma_);
  nh_.param("rho", rho_, rho_);
  nh_.param("kb", kb_, kb_);
  nh_.param("c_bound", c_bound_, c_bound_);
  nh_.param("use_blf", use_blf_, use_blf_);

  nh_.param("rbf_nodes", rbf_nodes_, rbf_nodes_);
  nh_.param("rbf_width", rbf_width_, rbf_width_);

  nh_.param("goal_current_addr", goal_current_addr_, goal_current_addr_);
  nh_.param("operating_mode_addr", operating_mode_addr_, operating_mode_addr_);
  nh_.param("torque_enable_addr", torque_enable_addr_, torque_enable_addr_);
  nh_.param("current_limit", current_limit_, current_limit_);
  nh_.param("torque_to_current", torque_to_current_, torque_to_current_);
  nh_.param("torque_cmd_is_current", torque_cmd_is_current_, torque_cmd_is_current_);
  nh_.param("torque_cmd_timeout", torque_cmd_timeout_, torque_cmd_timeout_);
  nh_.param("enable_current_mode", enable_current_mode_, enable_current_mode_);
  nh_.param("enable_pid_write", enable_pid_write_, enable_pid_write_);
  nh_.param("pid_write_rate_hz", pid_write_rate_hz_, pid_write_rate_hz_);
  nh_.param("enable_current_read", enable_current_read_, enable_current_read_);
  nh_.param("current_read_rate_hz", current_read_rate_hz_, current_read_rate_hz_);
  nh_.param("present_current_addr", present_current_addr_, present_current_addr_);
  nh_.param("pos_cmd_timeout", pos_cmd_timeout_, pos_cmd_timeout_);
  nh_.param("pos_pd_kp", pos_pd_kp_, pos_pd_kp_);
  nh_.param("pos_pd_kd", pos_pd_kd_, pos_pd_kd_);
  nh_.param("default_operating_mode", default_operating_mode_, default_operating_mode_);

  desired_sub_ = nh_.subscribe("desired_joint_states", 1, &NeuralAdaptivePidController::desiredCallback, this);
  pid_sub_ = nh_.subscribe("pid_cmd", 1, &NeuralAdaptivePidController::pidCallback, this);
  torque_sub_ = nh_.subscribe("torque_cmd", 1, &NeuralAdaptivePidController::torqueCallback, this);
  position_pd_sub_ = nh_.subscribe("position_cmd_pd", 1, &NeuralAdaptivePidController::positionPdCallback, this);
  position_paper_sub_ = nh_.subscribe("position_cmd_paper", 1, &NeuralAdaptivePidController::positionPaperCallback, this);

  write_custom_client_ = nh_.serviceClient<ttl_driver::WriteCustomValue>("/niryo_robot/ttl_driver/send_custom_value");
  write_pid_client_ = nh_.serviceClient<ttl_driver::WritePIDValue>("/niryo_robot/ttl_driver/write_pid_value");
  read_custom_client_ = nh_.serviceClient<ttl_driver::ReadCustomValue>("/niryo_robot/ttl_driver/read_custom_value");

  present_current_pub_ = nh_.advertise<std_msgs::Int32>("present_current_raw", 1);

  joint_state_.resize(joint_names_.size());
  for (auto& js : joint_state_)
  {
    js.w_hat.assign(static_cast<size_t>(rbf_nodes_), 0.0);
  }

  // Build simple RBF centers (same center value across all dimensions)
  rbf_centers_.clear();
  rbf_centers_.reserve(static_cast<size_t>(rbf_nodes_));
  if (rbf_nodes_ <= 1)
  {
    rbf_centers_.push_back(std::vector<double>(6, 0.0));
  }
  else
  {
    const double min_c = -2.5;
    const double max_c = 2.5;
    for (int i = 0; i < rbf_nodes_; ++i)
    {
      double c = min_c + (max_c - min_c) * static_cast<double>(i) / static_cast<double>(rbf_nodes_ - 1);
      rbf_centers_.push_back(std::vector<double>(6, c));
    }
  }

  ROS_INFO("NeuralAdaptivePidController: initialized with %zu joints", joint_names_.size());
  return true;
}

void NeuralAdaptivePidController::starting(const ros::Time& time)
{
  last_time_ = time;
  last_pid_write_ = time;
  last_current_read_ = time;
  pending_pid_.clear();
  pending_pid_valid_ = false;
  pending_torque_ = 0.0;
  pending_torque_time_ = ros::Time(0.0);
  pending_pos_pd_ = 0.0;
  pending_pos_pd_time_ = ros::Time(0.0);
  pending_pos_paper_ = 0.0;
  pending_pos_paper_time_ = ros::Time(0.0);
  for (auto& js : joint_state_)
  {
    js.e_int = 0.0;
    js.prev_theta = 0.0;
  }

  if (enable_current_mode_)
  {
    for (size_t i = 0; i < dxl_ids_.size(); ++i)
    {
      if (dxl_ids_[i] <= 0)
      {
        ROS_WARN("NeuralAdaptivePidController: dxl_id for %s is invalid; skipping mode config.",
                 joint_names_[i].c_str());
        continue;
      }
      configureMotorMode(static_cast<uint8_t>(dxl_ids_[i]));
    }
  }
}

void NeuralAdaptivePidController::update(const ros::Time& time, const ros::Duration& period)
{
  const double dt = period.toSec();
  if (dt <= 0.0)
  {
    return;
  }

  if (enable_pid_write_ && pending_pid_valid_)
  {
    const double min_dt = (pid_write_rate_hz_ > 0.0) ? (1.0 / pid_write_rate_hz_) : 0.0;
    if ((time - last_pid_write_).toSec() >= min_dt)
    {
      for (size_t i = 0; i < dxl_ids_.size(); ++i)
      {
        if (dxl_ids_[i] <= 0)
          continue;

        ttl_driver::WritePIDValue srv;
        srv.request.id = static_cast<uint8_t>(dxl_ids_[i]);
        srv.request.pos_p_gain = static_cast<uint16_t>(pending_pid_[0]);
        srv.request.pos_i_gain = static_cast<uint16_t>(pending_pid_[1]);
        srv.request.pos_d_gain = static_cast<uint16_t>(pending_pid_[2]);
        srv.request.vel_p_gain = static_cast<uint16_t>(pending_pid_[3]);
        srv.request.vel_i_gain = static_cast<uint16_t>(pending_pid_[4]);
        srv.request.ff1_gain = static_cast<uint16_t>(pending_pid_[5]);
        srv.request.ff2_gain = static_cast<uint16_t>(pending_pid_[6]);
        srv.request.vel_profile = 0;
        srv.request.acc_profile = 0;

        if (write_pid_client_.exists())
        {
          write_pid_client_.call(srv);
        }
      }
      last_pid_write_ = time;
      pending_pid_valid_ = false;
    }
  }

  if (enable_current_read_ && !dxl_ids_.empty())
  {
    const double min_dt = (current_read_rate_hz_ > 0.0) ? (1.0 / current_read_rate_hz_) : 0.0;
    if ((time - last_current_read_).toSec() >= min_dt)
    {
      const int dxl_id = dxl_ids_.front();
      if (dxl_id > 0 && read_custom_client_.exists())
      {
        ttl_driver::ReadCustomValue srv;
        srv.request.id = static_cast<uint8_t>(dxl_id);
        srv.request.reg_address = present_current_addr_;
        srv.request.byte_number = 2;
        if (read_custom_client_.call(srv) && (srv.response.status == 0 || srv.response.status == 1))
        {
          std_msgs::Int32 msg;
          msg.data = srv.response.value;
          present_current_pub_.publish(msg);
        }
      }
      last_current_read_ = time;
    }
  }

  for (size_t i = 0; i < joint_handles_.size(); ++i)
  {
    const int dxl_id = dxl_ids_[i];
    if (dxl_id <= 0)
    {
      // TODO: Set proper DXL ID for this joint.
      continue;
    }

    const std::string& name = joint_names_[i];
    double q = joint_handles_[i].getPosition();
    double qd = joint_handles_[i].getVelocity();

    const double q_des = desired_pos_.count(name) ? desired_pos_[name] : q;
    const double qd_des = desired_vel_.count(name) ? desired_vel_[name] : 0.0;
    const double qdd_des = desired_acc_.count(name) ? desired_acc_[name] : 0.0;

    double e = q_des - q;
    double e_dot = qd_des - qd;

    JointRuntimeState& js = joint_state_[i];
    js.e_int += e * dt;

    double theta = computeTheta(e, js.e_int, e_dot);
    double theta_dot = computeThetaDot(theta, js.prev_theta, dt);
    js.prev_theta = theta;

    std::vector<double> z = {e, e_dot, q, theta, qdd_des, theta_dot};
    std::vector<double> h = computeRbf(z);

    double kappa_d = computeKappaD(h, js.w_hat, theta, dt);

    double kd_total = kd_ + kappa_d;
    if (use_blf_)
    {
      const double denom = (c_bound_ * c_bound_) - (theta * theta);
      if (denom > 1e-6)
      {
        kd_total += kb_ / denom;
      }
      else
      {
        // prevent blow-up; clamp with a large term
        kd_total += kb_ / 1e-6;
      }
    }

    double tau = kd_total * theta;
    const bool torque_override = (time - pending_torque_time_).toSec() <= torque_cmd_timeout_;
    const bool pos_pd_active = (time - pending_pos_pd_time_).toSec() <= pos_cmd_timeout_;
    const bool pos_paper_active = (time - pending_pos_paper_time_).toSec() <= pos_cmd_timeout_;

    if (torque_override)
    {
      tau = pending_torque_;
    }
    else if (pos_pd_active)
    {
      const double e_pd = pending_pos_pd_ - q;
      const double e_pd_dot = 0.0 - qd;
      tau = (pos_pd_kp_ * e_pd) + (pos_pd_kd_ * e_pd_dot);
    }
    else if (pos_paper_active)
    {
      const double e_p = pending_pos_paper_ - q;
      const double e_p_dot = 0.0 - qd;
      js.e_int += e_p * dt;
      const double theta_p = computeTheta(e_p, js.e_int, e_p_dot);
      tau = kd_total * theta_p;
    }
    const double current = torque_cmd_is_current_ ? tau : (tau * torque_to_current_);

    int32_t current_raw = static_cast<int32_t>(std::round(current));
    if (current_raw > current_limit_)
      current_raw = current_limit_;
    if (current_raw < -current_limit_)
      current_raw = -current_limit_;

    writeGoalCurrent(static_cast<uint8_t>(dxl_id), current_raw);
  }

  last_time_ = time;
}

void NeuralAdaptivePidController::stopping(const ros::Time& /*time*/)
{
  if (!enable_current_mode_ || dxl_ids_.empty())
    return;

  // Restore default operating mode (factory default is 3 for position control).
  const int dxl_id = dxl_ids_.front();
  if (dxl_id <= 0)
    return;

  if (!write_custom_client_.waitForExistence(ros::Duration(2.0)))
    return;

  ttl_driver::WriteCustomValue torque_off;
  torque_off.request.id = static_cast<uint8_t>(dxl_id);
  torque_off.request.reg_address = torque_enable_addr_;
  torque_off.request.value = 0;
  torque_off.request.byte_number = 1;

  ttl_driver::WriteCustomValue mode;
  mode.request.id = static_cast<uint8_t>(dxl_id);
  mode.request.reg_address = operating_mode_addr_;
  mode.request.value = default_operating_mode_;
  mode.request.byte_number = 1;

  ttl_driver::WriteCustomValue torque_on;
  torque_on.request.id = static_cast<uint8_t>(dxl_id);
  torque_on.request.reg_address = torque_enable_addr_;
  torque_on.request.value = 1;
  torque_on.request.byte_number = 1;

  write_custom_client_.call(torque_off);
  write_custom_client_.call(mode);
  write_custom_client_.call(torque_on);
}

void NeuralAdaptivePidController::desiredCallback(const sensor_msgs::JointState::ConstPtr& msg)
{
  for (size_t i = 0; i < msg->name.size(); ++i)
  {
    const std::string& name = msg->name[i];
    if (!joint_index_.count(name))
      continue;

    if (i < msg->position.size())
      desired_pos_[name] = msg->position[i];
    if (i < msg->velocity.size())
      desired_vel_[name] = msg->velocity[i];
    if (i < msg->effort.size())
      desired_acc_[name] = msg->effort[i];
  }
}

void NeuralAdaptivePidController::pidCallback(const std_msgs::Float64MultiArray::ConstPtr& msg)
{
  if (msg->data.size() < 7)
  {
    ROS_WARN_THROTTLE(2.0, "NeuralAdaptivePidController: pid_cmd requires 7 values [pos_p,pos_i,pos_d,vel_p,vel_i,ff1,ff2].");
    return;
  }
  pending_pid_.assign(msg->data.begin(), msg->data.begin() + 7);
  pending_pid_valid_ = true;
}

void NeuralAdaptivePidController::torqueCallback(const std_msgs::Float64::ConstPtr& msg)
{
  pending_torque_ = msg->data;
  pending_torque_time_ = ros::Time::now();
}

void NeuralAdaptivePidController::positionPdCallback(const std_msgs::Float64::ConstPtr& msg)
{
  pending_pos_pd_ = msg->data;
  pending_pos_pd_time_ = ros::Time::now();
}

void NeuralAdaptivePidController::positionPaperCallback(const std_msgs::Float64::ConstPtr& msg)
{
  pending_pos_paper_ = msg->data;
  pending_pos_paper_time_ = ros::Time::now();
}

bool NeuralAdaptivePidController::configureMotorMode(uint8_t dxl_id)
{
  // torque off
  ttl_driver::WriteCustomValue torque_off;
  torque_off.request.id = dxl_id;
  torque_off.request.reg_address = torque_enable_addr_;
  torque_off.request.value = 0;
  torque_off.request.byte_number = 1;

  // set operating mode to current control (0)
  ttl_driver::WriteCustomValue mode;
  mode.request.id = dxl_id;
  mode.request.reg_address = operating_mode_addr_;
  mode.request.value = 0;
  mode.request.byte_number = 1;

  // torque on
  ttl_driver::WriteCustomValue torque_on;
  torque_on.request.id = dxl_id;
  torque_on.request.reg_address = torque_enable_addr_;
  torque_on.request.value = 1;
  torque_on.request.byte_number = 1;

  if (!write_custom_client_.waitForExistence(ros::Duration(2.0)))
  {
    ROS_WARN("NeuralAdaptivePidController: TTL custom write service not available.");
    return false;
  }

  bool ok = true;
  ok &= write_custom_client_.call(torque_off);
  ok &= write_custom_client_.call(mode);
  ok &= write_custom_client_.call(torque_on);

  if (!ok)
  {
    ROS_WARN("NeuralAdaptivePidController: Failed to configure mode for DXL id %u", dxl_id);
  }
  return ok;
}

bool NeuralAdaptivePidController::writeGoalCurrent(uint8_t dxl_id, int32_t current_raw)
{
  ttl_driver::WriteCustomValue req;
  req.request.id = dxl_id;
  req.request.reg_address = goal_current_addr_;
  req.request.value = current_raw;
  req.request.byte_number = 2;

  if (!write_custom_client_.exists())
  {
    return false;
  }

  return write_custom_client_.call(req);
}

double NeuralAdaptivePidController::computeTheta(double e, double e_int, double e_dot) const
{
  return (2.0 * kappa0_ * e) + (kappa0_ * kappa0_ * e_int) + e_dot;
}

double NeuralAdaptivePidController::computeThetaDot(double theta, double prev_theta, double dt) const
{
  if (dt <= 0.0)
    return 0.0;
  return (theta - prev_theta) / dt;
}

double NeuralAdaptivePidController::computeKappaD(const std::vector<double>& h,
                                                  std::vector<double>& w_hat,
                                                  double theta,
                                                  double dt) const
{
  if (h.size() != w_hat.size())
    return 0.0;

  const double theta_sq = theta * theta;
  for (size_t i = 0; i < w_hat.size(); ++i)
  {
    double w_dot = (gamma_ * alpha_ * theta_sq * h[i]) - (rho_ * w_hat[i]);
    w_hat[i] += w_dot * dt;
  }

  double dot = 0.0;
  for (size_t i = 0; i < w_hat.size(); ++i)
    dot += w_hat[i] * h[i];

  return alpha_ * dot;
}

std::vector<double> NeuralAdaptivePidController::computeRbf(const std::vector<double>& z) const
{
  std::vector<double> h;
  h.reserve(static_cast<size_t>(rbf_nodes_));

  const double denom = 2.0 * rbf_width_ * rbf_width_;
  for (const auto& c : rbf_centers_)
  {
    double dist_sq = 0.0;
    for (size_t i = 0; i < z.size() && i < c.size(); ++i)
    {
      const double d = z[i] - c[i];
      dist_sq += d * d;
    }
    h.push_back(std::exp(-dist_sq / denom));
  }

  return h;
}

}  // namespace niryo_robot_paper_controller

PLUGINLIB_EXPORT_CLASS(niryo_robot_paper_controller::NeuralAdaptivePidController, controller_interface::ControllerBase)
