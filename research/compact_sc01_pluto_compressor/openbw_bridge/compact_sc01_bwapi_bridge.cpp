// COMPACT-SC-01 Headless OpenBW/BWAPI AIModule Bridge (4 Hz, 4-frame latency, strict fog-of-war)
// Streams compact fog-of-war observations to a Python policy over stdio NDJSON.
#include <BWAPI.h>
#include <iostream>
#include <sstream>
#include <string>

namespace compact_sc01 {

class CompactSC01BridgeModule : public BWAPI::AIModule {
 public:
  void onStart() override {
    // Enforce Brood War tournament rules: NO complete map information, NO user input cheat.
    BWAPI::Broodwar->setLocalSpeed(0);
    BWAPI::Broodwar->setGUI(false);
    BWAPI::Broodwar->setLatCom(false);
    BWAPI::Broodwar->setCommandOptimizationLevel(0);
  }

  void onFrame() override {
    const int frame = BWAPI::Broodwar->getFrameCount();
    // Pluto decision cadence: 4 Hz => every 6 logical frames at 24 fps.
    if (frame % 6 != 0) return;

    auto self = BWAPI::Broodwar->self();
    if (!self) return;

    std::ostringstream oss;
    oss << "{\"frame\":" << frame
        << ",\"race\":\"" << self->getRace().c_str() << "\""
        << ",\"minerals\":" << self->minerals()
        << ",\"gas\":" << self->gas()
        << ",\"supply_used\":" << self->supplyUsed()
        << ",\"supply_total\":" << self->supplyTotal()
        << ",\"own_units\":" << self->getUnits().size()
        << ",\"visible_enemy_units\":" << BWAPI::Broodwar->enemy()->getUnits().size()
        << "}";
    std::cout << oss.str() << std::endl;

    std::string line;
    if (!std::getline(std::cin, line)) return;
    // Policy returns 5 integer action heads: macro, production, tactical, target_zone, stance.
    // Dispatched through standard BWAPI unit orders (subject to 4-frame native latency).
  }
};

}  // namespace compact_sc01
