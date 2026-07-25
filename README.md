# Forest Fire Containment Simulation

A Python-based simulation for modeling forest fire spread and containment using human agents to cut trees and block fire progression.

## Overview

This simulation models the spread of forest fires on a 2D grid and demonstrates how human agents can contain the fire by strategically cutting trees. The simulation considers various environmental factors including:

- **Wind speed and direction** - Affects fire spread probability
- **Terrain slope** - Fire spreads faster uphill
- **Fuel type** - Different vegetation types have different fire spread characteristics
- **Tree density** - Affects both fire spread and containment efforts

## Features

- **Realistic Fire Spread**: Fire spreads based on probabilistic models considering wind, slope, and fuel type
- **Intelligent Agents**: Human agents prioritize cells adjacent to fire front, in wind direction, and with high tree density
- **Visualization**: 2D grid visualization using matplotlib showing fire front, burned areas, cleared areas, and agent positions
- **Metrics Tracking**: Comprehensive metrics including burned area, cleared area, and containment percentage
- **Modular Design**: Object-oriented architecture for easy extension and modification

## Installation

```bash
# Clone the repository
git clone https://github.com/WildCauliflower/Wildfire.git
cd Wildfire

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Run a basic simulation

```python
from forest_fire_simulation import simulate

# Run with default parameters
results = simulate(
    grid_size=50,
    initial_fire_location=(25, 25),
    num_agents=5,
    wind_speed=20.0,
    wind_direction=45.0,
    num_time_steps=30,
    visualize=True
)
```

### Run examples

```bash
# Run all examples
python examples.py all

# Run specific example
python examples.py 1  # Basic simulation
python examples.py 2  # High wind scenario
python examples.py 3  # Many agents scenario
python examples.py 4  # Custom environment
python examples.py 5  # Comparison study
python examples.py 6  # Interactive demo
```

### Run tests

```bash
python -m unittest test_simulation.py -v
```

## Code Structure

### Main Classes

#### `Environment`
Manages the 2D forest grid with terrain, fuel types, and tree densities.
- Grid size: Configurable (default 100x100)
- Each cell has: fuel type, slope, tree density, and state
- Provides methods for accessing cells and their neighbors

#### `Fire`
Manages fire spread logic based on environmental factors.
- Spreads to neighboring cells based on probability calculations
- Considers wind speed/direction, slope, and fuel type
- Tracks fire history and burned areas

#### `Agent`
Represents human agents that can cut trees and move to contain fires.
- Has position, speed, and tree-cutting rate
- Can move toward high-priority cells or cut trees in current cell

#### `AgentManager`
Manages multiple agents and their actions for fire containment.
- Prioritizes cells adjacent to fire front
- Considers wind direction and tree density
- Tracks all agent actions in a log

### Fire Spread Rules

1. **Base Probability**: 0.5 (configurable)
2. **Wind Effect**: +0.1 per 10 km/h in wind direction
3. **Slope Effect**: +0.05 per 10 degrees uphill
4. **Fuel Type Multiplier**:
   - Forest: ×1.5
   - Shrub: ×1.2
   - Grass: ×1.0

### Containment Rules

Agents prioritize cells in this order:
1. Adjacent to fire front (highest priority)
2. In the direction of the wind (to block fire spread)
3. With the highest tree density (to maximize containment)

A cell with tree density ≤ 0 is considered "cleared" and cannot spread fire.

## Configuration Parameters

### Environment Parameters
- `grid_size`: Size of the square grid (default: 100)
- `fuel_types`: Grass, Shrub, Forest with different probabilities
- `slope_range`: Random slope for each cell (default: 0-45 degrees)
- `tree_density`: Based on fuel type (Grass: 0-10, Shrub: 10-30, Forest: 20-50)

### Fire Parameters
- `initial_location`: (x, y) coordinates of initial fire
- `wind_speed`: Wind speed in km/h (default: 20)
- `wind_direction`: Wind direction in degrees (0 = east, 90 = north)
- `base_spread_probability`: Base probability of fire spreading (default: 0.5)

### Agent Parameters
- `num_agents`: Number of human agents (default: 5)
- `agent_locations`: Initial positions of agents
- `speed`: Cells per time step (default: 1.0)
- `cutting_rate`: Trees per time step (default: 5.0)

### Simulation Parameters
- `num_time_steps`: Number of simulation time steps (default: 50)
- `visualize`: Whether to show visualizations (default: True)
- `save_visualizations`: Whether to save visualization images (default: False)

## Output

### Visualization
The simulation generates 2D grid visualizations showing:
- **Red**: Fire front (currently burning cells)
- **Black**: Burned areas
- **Green**: Cleared areas (tree density ≤ 0)
- **Dark Green**: Unburned forest
- **Blue**: Agent locations

### Metrics
- **Total Burned Area**: Number of cells that have been burned
- **Total Cleared Area**: Number of cells cleared by agents
- **Containment Percentage**: (Cleared cells adjacent to fire front) / (Total fire front cells) × 100
- **Fire Intensity**: Number of currently burning cells

### Action Log
Detailed log of all agent actions:
- "Agent 1 cut 5 trees at (x, y)"
- "Agent 2 moved to (x, y)"
- "Agent 3 retreated from fire to (x, y)"

## Example Scenarios

### Scenario 1: Basic Simulation
- Grid: 50x50
- Fire: Center (25, 25)
- Wind: 20 km/h at 45° (Northeast)
- Agents: 5
- Duration: 40 time steps

### Scenario 2: High Wind
- Grid: 60x60
- Fire: Center (30, 30)
- Wind: 50 km/h at 0° (East)
- Agents: 8
- Duration: 30 time steps

### Scenario 3: Many Agents
- Grid: 50x50
- Fire: Center (25, 25)
- Wind: 15 km/h at 90° (North)
- Agents: 15 with fast cutting (8 trees/time step)
- Duration: 30 time steps

## Extending the Simulation

### Adding New Fuel Types
```python
class FuelType(Enum):
    GRASS = "grass"
    SHRUB = "shrub"
    FOREST = "forest"
    CHAPARRAL = "chaparral"  # New fuel type

# Update Fire class to handle new fuel type
def _get_fuel_multiplier(self, fuel_type: FuelType) -> float:
    if fuel_type == FuelType.FOREST:
        return 1.5
    elif fuel_type == FuelType.SHRUB:
        return 1.2
    elif fuel_type == FuelType.CHAPARRAL:
        return 1.8  # Very flammable
    else:  # GRASS
        return 1.0
```

### Adding New Agent Behaviors
```python
class FirefighterAgent(Agent):
    """Specialized agent with water spraying capability."""
    
    def __init__(self, *args, water_capacity=100, **kwargs):
        super().__init__(*args, **kwargs)
        self.water_capacity = water_capacity
    
    def spray_water(self, cell):
        """Spray water to extinguish fire."""
        if self.water_capacity > 0 and cell.state == CellState.BURNING:
            cell.state = CellState.BURNED  # Extinguish fire
            self.water_capacity -= 10
            return True
        return False
```

## Performance Considerations

- **Grid Size**: Larger grids (100x100) provide more realistic simulations but require more computation
- **Time Steps**: More time steps allow for longer simulations but increase runtime
- **Agents**: More agents can contain fires better but increase computational complexity
- **Visualization**: Disabling visualization (`visualize=False`) significantly speeds up simulations

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -am 'Add some feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Inspired by cellular automaton fire models
- Built with numpy and matplotlib for efficient computation and visualization
- Designed for educational and research purposes

## Contact

For questions or feedback, please open an issue on the GitHub repository.
