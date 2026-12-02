# PlanetSim - Finish Line TODO

---

## Phases Complete

- Phase 0: Fix Incomplete Code Migrations (BLOCKING)
- Phase 1: Project Structure & Tooling Cleanup
- Phase H: Fix generation behaviour from human feedback
- Phase 2: Resolve Code TODOs & Missing Implementations (historical status)
- Phase 3: Complete Resource & Bonus Placement with Visualization
- Phase 4: Unit Testing Framework
- Phase F.1: Implement start location based on civilization
- Phase F.2: Add "old world"/"new world" functionality
- Phase F.3: Add game options API
- Phase 5.1: Basic In-Game Test
- Phase 5.2: Test All Map Sizes
- Phase 5.3: Test World Wrap Settings
- Phase 5.4 Gameplay Balancing
- Phase 5.5: Stress & Edge Case Testing

---

## Phase 6: Final Polish & Release

### 6.1 Add In-Game Help Text

- [ ] Add docstrings explaining PlanetSim features
- [ ] Document tunable MapConfig parameters for mod users

**Owner**: Documentation

### 6.2 Create User Guide

- [ ] Document parameter tuning guide
- [ ] Add guide for modders to include in mod packs

**Owner**: Documentation

### 6.3 Commit & Release

- [ ] Verify all code committed to master
- [ ] Tag release version (e.g., v1.0.0)
- [ ] Update README with release date and features
- [ ] Prepare release notes
- [ ] Verify PlanetSim.py is the only required file

**Owner**: Release management

---

## Mod TODOs

- [ ] integrate with CoM mod, adding custom rules for new features, terrains, and resources
- [ ] new vs old world resources?

---

## Standing Directives

1. **Resource verification is blocking**: Continue testing resource distribution and gameplay balance across generated maps; a single passing smoke run does not establish overall balance.
2. **Stability First**: If balancing requires parameter tweaks, document them in code comments and commit history.
3. **Test Before Shipping**: Every phase must include real testing, not just code review.
4. **Complete Over Perfect**: Focus on completing the work correctly rather than optimization. Performance tuning is Phase 5+.
