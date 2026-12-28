// Gazebo system plugin: independent record of a trial, straight from the physics engine.
//   $GZ_LOG_DIR/pose.csv      sim_t, wall_t, x, y, z, yaw of the model "jackal" every 0.02 s
//   $GZ_LOG_DIR/contacts.csv  sim_t, collision1, collision2, depth of contacts between the jackal and
//                             anything that is not the ground (one line per pair and 0.1 s)
// $GZ_SPEED (0..1) limits the real-time factor.
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>

#include <gazebo/common/common.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>

namespace gazebo
{
class TrialLogger : public SystemPlugin
{
public:
  void Load(int, char **) override
  {
    created_ = event::Events::ConnectWorldCreated([this](const std::string &name) { this->OnWorld(name); });
  }

private:
  void OnWorld(const std::string &name)
  {
    const char *dir = std::getenv("GZ_LOG_DIR");
    if (!dir)
      return;
    world_ = physics::get_world(name);
    pose_.open(std::string(dir) + "/pose.csv");
    contacts_.open(std::string(dir) + "/contacts.csv");
    pose_ << "sim_t,wall_t,x,y,z,yaw\n";
    contacts_ << "sim_t,c1,c2,depth\n" << std::flush;
    end_ = event::Events::ConnectWorldUpdateEnd([this]() { this->OnUpdate(); });
  }

  void OnUpdate()
  {
    auto engine = world_->Physics();
    if (!configured_)
    {
      engine->GetContactManager()->SetNeverDropContacts(true);
      const char *speed = std::getenv("GZ_SPEED");
      if (speed)
        engine->SetRealTimeUpdateRate(std::atof(speed) / engine->GetMaxStepSize());
      configured_ = true;
    }
    if (!model_)
    {
      model_ = world_->ModelByName("jackal");
      if (!model_)
        return;
    }
    const double t = world_->SimTime().Double();
    if (t - last_ >= 0.02 - 1e-6)
    {
      last_ = t;
      const auto p = model_->WorldPose();
      const double wall = std::chrono::duration<double>(
          std::chrono::system_clock::now().time_since_epoch()).count();
      pose_ << std::fixed << t << ',' << wall << ',' << p.Pos().X() << ',' << p.Pos().Y() << ','
            << p.Pos().Z() << ',' << p.Rot().Yaw() << '\n' << std::flush;
    }
    const auto *manager = engine->GetContactManager();
    const auto &list = manager->GetContacts();
    for (unsigned int i = 0; i < manager->GetContactCount(); ++i)
    {
      const auto *c = list[i];
      if (!c->collision1 || !c->collision2)
        continue;
      const std::string a = c->collision1->GetScopedName();
      const std::string b = c->collision2->GetScopedName();
      const bool ja = a.find("jackal::") != std::string::npos;
      const bool jb = b.find("jackal::") != std::string::npos;
      if (ja == jb || (a + b).find("ground_plane") != std::string::npos)
        continue;
      double &seen = pairs_[a + "," + b];
      if (seen > 0 && t - seen < 0.1)
        continue;
      seen = t;
      contacts_ << std::fixed << t << ',' << a << ',' << b << ',' << (c->count > 0 ? c->depths[0] : 0.0)
                << '\n' << std::flush;
    }
  }

  event::ConnectionPtr created_, end_;
  physics::WorldPtr world_;
  physics::ModelPtr model_;
  std::ofstream pose_, contacts_;
  std::map<std::string, double> pairs_;
  double last_ = -1.0;
  bool configured_ = false;
};
GZ_REGISTER_SYSTEM_PLUGIN(TrialLogger)
}  // namespace gazebo
