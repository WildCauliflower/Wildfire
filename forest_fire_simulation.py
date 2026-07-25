#!/usr/bin/env python3
"""
Forest Fire Containment Simulation

A Python-based simulation for modeling forest fire spread and containment 
using human agents to cut trees and block fire progression.

Author: Wildfire Simulation System
Date: 2024
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import math
import random
from collections import defaultdict
import copy


class CellState(Enum):
    """Enumeration for cell states in the forest grid."""
    UNBURNED = 0
    BURNING = 1
    BURNED = 2
    CLEARED = 3


class FuelType(Enum):
    """Enumeration for fuel types affecting fire spread."""
    GRASS = "grass"
    SHRUB = "shrub"
    FOREST = "forest"


@dataclass
class Cell:
    """
    Represents a single cell in the forest grid.
    
    Attributes:
        fuel_type: Type of vegetation (grass, shrub, forest)
        slope: Terrain slope in degrees
        tree_density: Number of trees per cell
        state: Current state of the cell (unburned, burning, burned, cleared)
        x, y: Grid coordinates
    """
    fuel_type: FuelType
    slope: float  # degrees
    tree_density: float  # number of trees
    state: CellState = CellState.UNBURNED
    x: int = -1
    y: int = -1
    
    def is_burnable(self) -> bool:
        """Check if cell can burn (not burned or cleared)."""
        return self.state == CellState.UNBURNED and self.tree_density > 0
    
    def is_flammable(self) -> bool:
        """Check if cell is currently burning."""
        return self.state == CellState.BURNING
    
    def is_blocked(self) -> bool:
        """Check if cell cannot spread fire (burned or cleared)."""
        return self.state in [CellState.BURNED, CellState.CLEARED]


@dataclass
class Agent:
    """
    Represents a human agent that can cut trees and move to contain fires.
    
    Attributes:
        agent_id: Unique identifier for the agent
        x, y: Current grid coordinates
        speed: Cells per time step
        cutting_rate: Trees per time step
        current_action: Description of current action
    """
    agent_id: int
    x: int
    y: int
    speed: float = 1.0
    cutting_rate: float = 5.0
    current_action: str = "idle"
    
    def get_position(self) -> Tuple[int, int]:
        """Get current position as tuple."""
        return (self.x, self.y)
    
    def move_towards(self, target_x: int, target_y: int, max_distance: float = 1.0) -> Tuple[int, int]:
        """
        Calculate new position moving towards target.
        
        Args:
            target_x, target_y: Target coordinates
            max_distance: Maximum distance to move
            
        Returns:
            New (x, y) position
        """
        dx = target_x - self.x
        dy = target_y - self.y
        distance = math.sqrt(dx**2 + dy**2)
        
        if distance <= max_distance:
            return (target_x, target_y)
        else:
            # Move proportionally
            ratio = max_distance / distance
            new_x = self.x + int(dx * ratio)
            new_y = self.y + int(dy * ratio)
            return (new_x, new_y)
    
    def can_cut_trees(self, cell: Cell) -> bool:
        """Check if agent can cut trees in current cell."""
        return (cell.tree_density > 0 and 
                cell.state != CellState.BURNED and
                cell.state != CellState.BURNING)


class Environment:
    """
    Manages the 2D forest grid with terrain, fuel types, and tree densities.
    
    The grid is a 100x100 cellular automaton where each cell has properties
    that affect fire spread and containment.
    """
    
    def __init__(self, grid_size: int = 100):
        """
        Initialize the forest environment.
        
        Args:
            grid_size: Size of the square grid (default 100x100)
        """
        self.grid_size = grid_size
        self.grid: np.ndarray = np.empty((grid_size, grid_size), dtype=object)
        self._initialize_grid()
        
        # Track fire front cells for quick access
        self.fire_front: Set[Tuple[int, int]] = set()
        self.burning_cells: Set[Tuple[int, int]] = set()
        self.cleared_cells: Set[Tuple[int, int]] = set()
        
    def _initialize_grid(self):
        """Initialize the grid with random but realistic terrain properties."""
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                # Random fuel type with different probabilities
                fuel_rand = random.random()
                if fuel_rand < 0.3:
                    fuel_type = FuelType.GRASS
                elif fuel_rand < 0.7:
                    fuel_type = FuelType.SHRUB
                else:
                    fuel_type = FuelType.FOREST
                
                # Random slope (0-45 degrees, most areas are flat)
                slope = random.uniform(0, 45)
                
                # Tree density based on fuel type
                if fuel_type == FuelType.GRASS:
                    tree_density = random.uniform(0, 10)
                elif fuel_type == FuelType.SHRUB:
                    tree_density = random.uniform(10, 30)
                else:  # FOREST
                    tree_density = random.uniform(20, 50)
                
                self.grid[x, y] = Cell(
                    fuel_type=fuel_type,
                    slope=slope,
                    tree_density=tree_density,
                    state=CellState.UNBURNED,
                    x=x,
                    y=y
                )
    
    def get_cell(self, x: int, y: int) -> Optional[Cell]:
        """Get cell at coordinates, handling bounds."""
        if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
            return self.grid[x, y]
        return None
    
    def get_neighbors(self, x: int, y: int) -> List[Tuple[int, int]]:
        """Get 8-directional neighbors of a cell."""
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    neighbors.append((nx, ny))
        return neighbors
    
    def update_fire_front(self):
        """Update the set of fire front cells (burning cells)."""
        self.fire_front = set()
        self.burning_cells = set()
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if self.grid[x, y].state == CellState.BURNING:
                    self.fire_front.add((x, y))
                    self.burning_cells.add((x, y))
    
    def update_cleared_cells(self):
        """Update the set of cleared cells."""
        self.cleared_cells = set()
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if self.grid[x, y].state == CellState.CLEARED:
                    self.cleared_cells.add((x, y))
    
    def get_fire_front_cells(self) -> Set[Tuple[int, int]]:
        """Get current fire front cells."""
        return self.fire_front
    
    def get_burning_cells(self) -> Set[Tuple[int, int]]:
        """Get all currently burning cells."""
        return self.burning_cells
    
    def get_cleared_cells(self) -> Set[Tuple[int, int]]:
        """Get all cleared cells."""
        return self.cleared_cells
    
    def get_adjacent_to_fire(self) -> Set[Tuple[int, int]]:
        """Get cells adjacent to the fire front."""
        adjacent = set()
        for (fx, fy) in self.fire_front:
            for (nx, ny) in self.get_neighbors(fx, fy):
                cell = self.get_cell(nx, ny)
                if cell and not cell.is_blocked():
                    adjacent.add((nx, ny))
        return adjacent
    
    def get_statistics(self) -> Dict[str, int]:
        """Get environment statistics."""
        counts = {
            'unburned': 0,
            'burning': 0,
            'burned': 0,
            'cleared': 0
        }
        
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                state = self.grid[x, y].state
                counts[state.name.lower()] += 1
        
        return counts


class Fire:
    """
    Manages fire spread logic based on environmental factors.
    
    Fire spreads to neighboring cells based on probability calculations
    that consider wind, slope, and fuel type.
    """
    
    def __init__(self, environment: Environment, 
                 initial_location: Tuple[int, int],
                 wind_speed: float = 20.0, 
                 wind_direction: float = 0.0,
                 base_spread_probability: float = 0.5):
        """
        Initialize the fire simulation.
        
        Args:
            environment: The forest environment
            initial_location: (x, y) coordinates of initial fire
            wind_speed: Wind speed in km/h
            wind_direction: Wind direction in degrees (0 = east, 90 = north)
            base_spread_probability: Base probability of fire spreading
        """
        self.environment = environment
        self.wind_speed = wind_speed
        self.wind_direction = wind_direction
        self.base_spread_probability = base_spread_probability
        
        # Initialize fire at starting location
        x, y = initial_location
        if self.environment.get_cell(x, y):
            self.environment.grid[x, y].state = CellState.BURNING
        
        # Update fire front
        self.environment.update_fire_front()
        
        # Track fire history
        self.burned_area: Set[Tuple[int, int]] = set()
        self.spread_history: List[Set[Tuple[int, int]]] = []
        
    def calculate_spread_probability(self, from_cell: Cell, to_cell: Cell) -> float:
        """
        Calculate the probability of fire spreading from one cell to another.
        
        Args:
            from_cell: Cell where fire is currently burning
            to_cell: Target cell for potential spread
            
        Returns:
            Probability of fire spreading (0.0 to 1.0)
        """
        if to_cell.is_blocked():
            return 0.0
            
        # Base probability
        prob = self.base_spread_probability
        
        # Wind effect
        # Calculate direction from burning cell to target cell
        dx = to_cell.x - from_cell.x
        dy = to_cell.y - from_cell.y
        
        # Convert wind direction to radians
        wind_rad = math.radians(self.wind_direction)
        
        # Direction from burning to target cell
        target_angle = math.degrees(math.atan2(dy, dx))
        if target_angle < 0:
            target_angle += 360
        
        # Calculate angle difference between wind direction and spread direction
        angle_diff = abs(target_angle - self.wind_direction) % 360
        
        # Wind effect is strongest when spreading in wind direction
        # (angle difference close to 0 or 360)
        wind_factor = 1.0 - (angle_diff / 180.0)  # 1.0 when same direction, 0.0 when opposite
        wind_effect = 0.1 * (self.wind_speed / 10.0) * wind_factor
        prob += wind_effect
        
        # Slope effect - fire spreads faster uphill
        slope_diff = to_cell.slope - from_cell.slope
        if slope_diff > 0:  # Uphill
            slope_effect = 0.05 * (slope_diff / 10.0)
            prob += slope_effect
        
        # Fuel type effect
        fuel_multiplier = self._get_fuel_multiplier(to_cell.fuel_type)
        prob *= fuel_multiplier
        
        # Clamp probability between 0 and 1
        prob = max(0.0, min(1.0, prob))
        
        return prob
    
    def _get_fuel_multiplier(self, fuel_type: FuelType) -> float:
        """Get fuel type multiplier for fire spread."""
        if fuel_type == FuelType.FOREST:
            return 1.5
        elif fuel_type == FuelType.SHRUB:
            return 1.2
        else:  # GRASS
            return 1.0
    
    def spread(self):
        """
        Spread fire to neighboring cells based on probabilities.
        
        This method processes all currently burning cells and attempts
        to spread fire to their neighbors.
        """
        new_burning: Set[Tuple[int, int]] = set()
        
        # Get current burning cells
        burning_cells = list(self.environment.get_burning_cells())
        
        for (x, y) in burning_cells:
            cell = self.environment.get_cell(x, y)
            if not cell or cell.state != CellState.BURNING:
                continue
            
            # Mark this cell as burned after this time step
            cell.state = CellState.BURNED
            self.burned_area.add((x, y))
            
            # Try to spread to neighbors
            for (nx, ny) in self.environment.get_neighbors(x, y):
                neighbor = self.environment.get_cell(nx, ny)
                if not neighbor or neighbor.is_blocked():
                    continue
                
                # Calculate spread probability
                prob = self.calculate_spread_probability(cell, neighbor)
                
                # Random chance to spread
                if random.random() < prob:
                    neighbor.state = CellState.BURNING
                    new_burning.add((nx, ny))
        
        # Update fire front
        self.environment.update_fire_front()
        
        # Record spread history
        self.spread_history.append(new_burning.copy())
        
        return new_burning
    
    def get_total_burned_area(self) -> int:
        """Get total number of cells that have been burned."""
        return len(self.burned_area)
    
    def get_fire_intensity(self) -> float:
        """Get current fire intensity (number of burning cells)."""
        return len(self.environment.get_burning_cells())


class AgentManager:
    """
    Manages multiple human agents and their actions for fire containment.
    
    Agents prioritize cells adjacent to fire front, in wind direction,
    and with highest tree density.
    """
    
    def __init__(self, agents: List[Agent], environment: Environment, fire: Fire):
        """
        Initialize agent manager.
        
        Args:
            agents: List of Agent objects
            environment: The forest environment
            fire: The fire simulation
        """
        self.agents = agents
        self.environment = environment
        self.fire = fire
        self.action_log: List[str] = []
        
    def get_agent_priority_cells(self, agent: Agent) -> List[Tuple[int, int]]:
        """
        Get prioritized list of cells for an agent to target.
        
        Priority order:
        1. Adjacent to fire front
        2. In wind direction
        3. Highest tree density
        
        Args:
            agent: The agent to get priorities for
            
        Returns:
            List of (x, y) coordinates sorted by priority
        """
        # Get all cells adjacent to fire front
        adjacent_to_fire = self.environment.get_adjacent_to_fire()
        
        # Get all unburned, unblocked cells
        all_valid_cells = []
        for x in range(self.environment.grid_size):
            for y in range(self.environment.grid_size):
                cell = self.environment.get_cell(x, y)
                if cell and cell.is_burnable():
                    all_valid_cells.append((x, y))
        
        # Calculate wind direction vector
        wind_rad = math.radians(self.fire.wind_direction)
        wind_dx = math.cos(wind_rad)
        wind_dy = math.sin(wind_rad)
        
        def priority_score(pos: Tuple[int, int]) -> float:
            """Calculate priority score for a position."""
            x, y = pos
            cell = self.environment.get_cell(x, y)
            if not cell:
                return -1.0
            
            score = 0.0
            
            # Highest priority: adjacent to fire front
            if pos in adjacent_to_fire:
                score += 1000.0
            
            # Wind direction alignment
            agent_x, agent_y = agent.get_position()
            dx = x - agent_x
            dy = y - agent_y
            
            # Dot product with wind direction
            alignment = dx * wind_dx + dy * wind_dy
            score += alignment * 10.0
            
            # Tree density (higher is better for containment)
            score += cell.tree_density
            
            # Distance from agent (closer is better)
            distance = math.sqrt(dx**2 + dy**2)
            if distance > 0:
                score -= distance * 0.1
            
            return score
        
        # Sort by priority score (descending)
        prioritized = sorted(all_valid_cells, key=priority_score, reverse=True)
        
        return prioritized
    
    def update_agents(self):
        """
        Update all agents' actions for the current time step.
        
        Each agent will either move toward a high-priority cell or
        cut trees in their current cell.
        """
        # Get fire front cells for reference
        fire_front = self.environment.get_fire_front_cells()
        
        # Track which cells are being targeted by agents
        targeted_cells: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        
        for agent in self.agents:
            current_cell = self.environment.get_cell(agent.x, agent.y)
            
            if not current_cell:
                continue
            
            # Check if current cell is on fire
            if current_cell.state == CellState.BURNING:
                # Agent must move away from fire
                self._move_agent_away_from_fire(agent)
                continue
            
            # Get priority cells for this agent
            priority_cells = self.get_agent_priority_cells(agent)
            
            # Find best target that isn't already being handled by too many agents
            best_target = None
            best_score = -float('inf')
            
            for cell_pos in priority_cells:
                cell = self.environment.get_cell(cell_pos[0], cell_pos[1])
                if not cell or cell.is_blocked():
                    continue
                
                # Calculate distance from agent
                dx = cell_pos[0] - agent.x
                dy = cell_pos[1] - agent.y
                distance = math.sqrt(dx**2 + dy**2)
                
                # Skip if too far (agents can only move 1 cell per step)
                if distance > agent.speed:
                    continue
                
                # Check if this cell is already being targeted by many agents
                num_agents_at_cell = len(targeted_cells.get(cell_pos, []))
                if num_agents_at_cell >= 2:  # Limit agents per cell
                    continue
                
                # Score based on priority and distance
                score = self._calculate_cell_score(cell, cell_pos, agent, fire_front)
                
                if score > best_score:
                    best_score = score
                    best_target = cell_pos
            
            if best_target:
                targeted_cells[best_target].append(agent.agent_id)
                
                # Check if agent is already at the target
                if (agent.x, agent.y) == best_target:
                    # Cut trees in current cell
                    self._cut_trees(agent, current_cell)
                else:
                    # Move toward target
                    self._move_agent_toward(agent, best_target)
            else:
                # No good target found, cut trees in current cell if possible
                if agent.can_cut_trees(current_cell):
                    self._cut_trees(agent, current_cell)
                else:
                    # Log idle action
                    action = f"Agent {agent.agent_id} idle at ({agent.x}, {agent.y})"
                    self.action_log.append(action)
                    agent.current_action = "idle"
        
        return self.action_log
    
    def _calculate_cell_score(self, cell: Cell, pos: Tuple[int, int], 
                              agent: Agent, fire_front: Set[Tuple[int, int]]) -> float:
        """Calculate comprehensive score for a cell."""
        score = 0.0
        
        # Adjacent to fire front
        if pos in self.environment.get_adjacent_to_fire():
            score += 100.0
        
        # In wind direction from fire
        wind_rad = math.radians(self.fire.wind_direction)
        for (fx, fy) in fire_front:
            dx = pos[0] - fx
            dy = pos[1] - fy
            if dx == 0 and dy == 0:
                continue
            
            # Normalize direction
            dist = math.sqrt(dx**2 + dy**2)
            if dist > 0:
                dx /= dist
                dy /= dist
            
            # Dot product with wind direction
            alignment = dx * math.cos(wind_rad) + dy * math.sin(wind_rad)
            if alignment > 0.7:  # Strong alignment with wind
                score += 50.0 * alignment
        
        # Tree density
        score += cell.tree_density * 0.1
        
        # Distance from agent
        agent_dx = pos[0] - agent.x
        agent_dy = pos[1] - agent.y
        distance = math.sqrt(agent_dx**2 + agent_dy**2)
        score -= distance * 0.5
        
        return score
    
    def _move_agent_toward(self, agent: Agent, target: Tuple[int, int]):
        """Move agent toward target position."""
        new_x, new_y = agent.move_towards(target[0], target[1], agent.speed)
        
        # Check if new position is valid
        new_cell = self.environment.get_cell(new_x, new_y)
        if new_cell and new_cell.state != CellState.BURNING:
            agent.x = new_x
            agent.y = new_y
            action = f"Agent {agent.agent_id} moved to ({new_x}, {new_y})"
            self.action_log.append(action)
            agent.current_action = f"moved to ({new_x}, {new_y})"
        else:
            # Can't move there, stay and cut trees
            current_cell = self.environment.get_cell(agent.x, agent.y)
            if current_cell and agent.can_cut_trees(current_cell):
                self._cut_trees(agent, current_cell)
    
    def _move_agent_away_from_fire(self, agent: Agent):
        """Move agent away from fire."""
        # Find direction away from nearest fire
        fire_front = self.environment.get_fire_front_cells()
        if not fire_front:
            return
        
        # Find closest fire cell
        closest_fire = None
        min_distance = float('inf')
        
        for (fx, fy) in fire_front:
            distance = math.sqrt((fx - agent.x)**2 + (fy - agent.y)**2)
            if distance < min_distance:
                min_distance = distance
                closest_fire = (fx, fy)
        
        if closest_fire:
            # If agent is at the same position as fire, move in a random direction
            if (agent.x, agent.y) == closest_fire:
                # Try to move in a random direction
                directions = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
                random.shuffle(directions)
                
                for dx, dy in directions:
                    new_x, new_y = agent.x + dx, agent.y + dy
                    new_cell = self.environment.get_cell(new_x, new_y)
                    if new_cell and new_cell.state != CellState.BURNING:
                        agent.x = new_x
                        agent.y = new_y
                        action = f"Agent {agent.agent_id} retreated from fire to ({new_x}, {new_y})"
                        self.action_log.append(action)
                        agent.current_action = f"retreated to ({new_x}, {new_y})"
                        return
            else:
                # Move in opposite direction
                opposite_x = agent.x * 2 - closest_fire[0]
                opposite_y = agent.y * 2 - closest_fire[1]
                
                new_x, new_y = agent.move_towards(opposite_x, opposite_y, agent.speed)
                
                new_cell = self.environment.get_cell(new_x, new_y)
                if new_cell and new_cell.state != CellState.BURNING:
                    agent.x = new_x
                    agent.y = new_y
                    action = f"Agent {agent.agent_id} retreated from fire to ({new_x}, {new_y})"
                    self.action_log.append(action)
                    agent.current_action = f"retreated to ({new_x}, {new_y})"
    
    def _cut_trees(self, agent: Agent, cell: Cell):
        """Cut trees in the current cell."""
        if not agent.can_cut_trees(cell):
            return
        
        # Calculate how many trees to cut
        trees_to_cut = min(agent.cutting_rate, cell.tree_density)
        cell.tree_density -= trees_to_cut
        
        # Check if cell is now cleared
        if cell.tree_density <= 0:
            cell.state = CellState.CLEARED
            cell.tree_density = 0
        
        action = f"Agent {agent.agent_id} cut {trees_to_cut:.1f} trees at ({cell.x}, {cell.y})"
        self.action_log.append(action)
        agent.current_action = f"cut {trees_to_cut:.1f} trees"
    
    def get_action_log(self) -> List[str]:
        """Get the log of all agent actions."""
        return self.action_log
    
    def get_containment_percentage(self) -> float:
        """
        Calculate containment percentage.
        
        Returns:
            Percentage of fire front cells that are adjacent to cleared cells
        """
        fire_front = self.environment.get_fire_front_cells()
        if not fire_front:
            return 100.0  # No fire, fully contained
        
        contained_count = 0
        
        for (fx, fy) in fire_front:
            # Check if any neighbor is cleared
            for (nx, ny) in self.environment.get_neighbors(fx, fy):
                neighbor = self.environment.get_cell(nx, ny)
                if neighbor and neighbor.state == CellState.CLEARED:
                    contained_count += 1
                    break
        
        return (contained_count / len(fire_front)) * 100.0


def visualize_environment(environment: Environment, agents: List[Agent], 
                         time_step: int = 0, save_path: Optional[str] = None):
    """
    Create a 2D visualization of the forest fire simulation.
    
    Args:
        environment: The forest environment
        agents: List of agents
        time_step: Current time step
        save_path: Optional path to save the figure
        
    Returns:
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create a grid for visualization
    grid_size = environment.grid_size
    
    # Initialize color grid
    color_grid = np.zeros((grid_size, grid_size, 3))
    
    # Color mapping
    colors = {
        CellState.UNBURNED: [0.2, 0.6, 0.2],    # Dark green
        CellState.BURNING: [1.0, 0.0, 0.0],     # Red
        CellState.BURNED: [0.0, 0.0, 0.0],      # Black
        CellState.CLEARED: [0.0, 1.0, 0.0]       # Bright green
    }
    
    # Fill color grid
    for x in range(grid_size):
        for y in range(grid_size):
            cell = environment.get_cell(x, y)
            if cell:
                color_grid[x, y] = colors[cell.state]
    
    # Display the grid
    ax.imshow(color_grid, origin='lower')
    
    # Add grid lines
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(0, grid_size, 10))
    ax.set_yticks(range(0, grid_size, 10))
    ax.set_xticklabels(range(0, grid_size, 10))
    ax.set_yticklabels(range(0, grid_size, 10))
    
    # Mark agent positions
    for agent in agents:
        ax.add_patch(patches.Circle(
            (agent.y, agent.x), 
            radius=0.4, 
            facecolor='blue', 
            edgecolor='white',
            linewidth=1
        ))
        # Add agent ID
        ax.text(agent.y, agent.x, str(agent.agent_id), 
                ha='center', va='center', color='white', fontsize=8)
    
    # Add legend
    legend_elements = [
        patches.Patch(facecolor=[0.2, 0.6, 0.2], label='Unburned'),
        patches.Patch(facecolor=[1.0, 0.0, 0.0], label='Burning'),
        patches.Patch(facecolor=[0.0, 0.0, 0.0], label='Burned'),
        patches.Patch(facecolor=[0.0, 1.0, 0.0], label='Cleared'),
        patches.Circle((0, 0), radius=0.4, facecolor='blue', label='Agent')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    ax.set_title(f'Forest Fire Simulation - Time Step {time_step}', fontsize=14)
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def simulate(grid_size: int = 100,
             initial_fire_location: Tuple[int, int] = (50, 50),
             num_agents: int = 5,
             agent_locations: Optional[List[Tuple[int, int]]] = None,
             wind_speed: float = 20.0,
             wind_direction: float = 45.0,
             base_spread_probability: float = 0.5,
             num_time_steps: int = 50,
             agent_speed: float = 1.0,
             agent_cutting_rate: float = 5.0,
             visualize: bool = True,
             save_visualizations: bool = False,
             output_dir: str = "./output") -> Dict:
    """
    Run the complete forest fire containment simulation.
    
    Args:
        grid_size: Size of the forest grid
        initial_fire_location: Starting (x, y) of the fire
        num_agents: Number of human agents
        agent_locations: Initial positions of agents (if None, random)
        wind_speed: Wind speed in km/h
        wind_direction: Wind direction in degrees
        base_spread_probability: Base fire spread probability
        num_time_steps: Number of simulation time steps
        agent_speed: Agent movement speed (cells per time step)
        agent_cutting_rate: Trees cut per time step per agent
        visualize: Whether to show visualizations
        save_visualizations: Whether to save visualization images
        output_dir: Directory to save outputs
        
    Returns:
        Dictionary containing simulation results and metrics
    """
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    print(f"Starting forest fire containment simulation...")
    print(f"Grid size: {grid_size}x{grid_size}")
    print(f"Initial fire at: {initial_fire_location}")
    print(f"Wind: {wind_speed} km/h at {wind_direction}°")
    print(f"Agents: {num_agents}")
    print(f"Time steps: {num_time_steps}")
    print("-" * 50)
    
    # Initialize environment
    environment = Environment(grid_size=grid_size)
    
    # Initialize fire
    fire = Fire(
        environment=environment,
        initial_location=initial_fire_location,
        wind_speed=wind_speed,
        wind_direction=wind_direction,
        base_spread_probability=base_spread_probability
    )
    
    # Initialize agents
    agents = []
    if agent_locations and len(agent_locations) == num_agents:
        for i, (x, y) in enumerate(agent_locations):
            agents.append(Agent(
                agent_id=i+1,
                x=x,
                y=y,
                speed=agent_speed,
                cutting_rate=agent_cutting_rate
            ))
    else:
        # Place agents randomly around the fire
        for i in range(num_agents):
            # Place agents in a circle around the fire
            angle = 2 * math.pi * i / num_agents
            distance = 15 + random.uniform(-5, 5)
            x = initial_fire_location[0] + int(distance * math.cos(angle))
            y = initial_fire_location[1] + int(distance * math.sin(angle))
            
            # Ensure within bounds
            x = max(0, min(grid_size - 1, x))
            y = max(0, min(grid_size - 1, y))
            
            agents.append(Agent(
                agent_id=i+1,
                x=x,
                y=y,
                speed=agent_speed,
                cutting_rate=agent_cutting_rate
            ))
    
    # Initialize agent manager
    agent_manager = AgentManager(agents=agents, environment=environment, fire=fire)
    
    # Run simulation
    results = {
        'time_steps': [],
        'burned_area': [],
        'cleared_area': [],
        'containment_percentage': [],
        'fire_intensity': [],
        'action_logs': [],
        'final_metrics': {}
    }
    
    # Create output directory if saving
    if save_visualizations:
        import os
        os.makedirs(output_dir, exist_ok=True)
            # Ensure output_dir has trailing slash
        if not output_dir.endswith("/"):
            output_dir += "/"
    
    for time_step in range(num_time_steps):
        print(f"\nTime Step {time_step + 1}/{num_time_steps}")
        
        # Update fire spread
        new_burning = fire.spread()
        print(f"  Fire spread to {len(new_burning)} new cells")
        
        # Update agents
        agent_manager.update_agents()
        action_log = agent_manager.get_action_log()
        
        # Get current statistics
        stats = environment.get_statistics()
        containment_pct = agent_manager.get_containment_percentage()
        fire_intensity = fire.get_fire_intensity()
        
        print(f"  Burning: {stats['burning']}, Burned: {stats['burned']}, "
              f"Cleared: {stats['cleared']}, Containment: {containment_pct:.1f}%")
        
        # Store results
        results['time_steps'].append(time_step + 1)
        results['burned_area'].append(stats['burned'])
        results['cleared_area'].append(stats['cleared'])
        results['containment_percentage'].append(containment_pct)
        results['fire_intensity'].append(fire_intensity)
        results['action_logs'].append(action_log.copy())
        
        # Visualize
        if visualize or save_visualizations:
            fig = visualize_environment(
                environment=environment,
                agents=agents,
                time_step=time_step + 1
            )
            
            if save_visualizations:
                save_path = f"{output_dir}/step_{time_step+1:03d}.png"
                fig.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close(fig)
            elif visualize:
                plt.show(block=False)
                plt.pause(0.1)
                plt.close(fig)
        
        # Check if fire is out
        if stats['burning'] == 0 and len(new_burning) == 0:
            print(f"Fire extinguished at time step {time_step + 1}")
            break
    
    # Final metrics
    final_stats = environment.get_statistics()
    final_containment = agent_manager.get_containment_percentage()
    
    results['final_metrics'] = {
        'total_burned_area': final_stats['burned'],
        'total_cleared_area': final_stats['cleared'],
        'final_containment_percentage': final_containment,
        'final_fire_intensity': fire.get_fire_intensity(),
        'total_actions': len(results['action_logs'])
    }
    
    print("\n" + "=" * 50)
    print("SIMULATION COMPLETE")
    print("=" * 50)
    print(f"Total Burned Area: {final_stats['burned']} cells")
    print(f"Total Cleared Area: {final_stats['cleared']} cells")
    print(f"Final Containment: {final_containment:.1f}%")
    print(f"Fire Status: {'EXTINGUISHED' if final_stats['burning'] == 0 else 'ACTIVE'}")
    
    return results


def create_animation(results: Dict, environment: Environment, agents: List[Agent],
                     output_path: str = "./output/animation.gif"):
    """
    Create an animated GIF of the simulation.
    
    Args:
        results: Simulation results dictionary
        environment: Final environment state
        agents: List of agents
        output_path: Path to save the animation
    """
    import imageio
    import os
    
    # Create temporary directory for frames
    temp_dir = "./output/frames"
    os.makedirs(temp_dir, exist_ok=True)
    
    # Re-run simulation to capture frames
    # (In a real implementation, we'd save frames during simulation)
    print("Creating animation...")
    
    # For now, just create a simple animation from saved images
    try:
        images = []
        for step in results['time_steps']:
            frame_path = f"./output/step_{step:03d}.png"
            if os.path.exists(frame_path):
                images.append(imageio.imread(frame_path))
        
        if images:
            imageio.mimsave(output_path, images, fps=5)
            print(f"Animation saved to {output_path}")
        else:
            print("No frames found for animation")
    except Exception as e:
        print(f"Could not create animation: {e}")


def plot_metrics(results: Dict, output_path: str = "./output/metrics.png"):
    """
    Plot simulation metrics over time.
    
    Args:
        results: Simulation results dictionary
        output_path: Path to save the plot
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
    
    # Burned and cleared area
    ax1.plot(results['time_steps'], results['burned_area'], 'r-', label='Burned Area')
    ax1.plot(results['time_steps'], results['cleared_area'], 'g-', label='Cleared Area')
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('Area (cells)')
    ax1.set_title('Burned vs Cleared Area Over Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Containment percentage
    ax2.plot(results['time_steps'], results['containment_percentage'], 'b-', label='Containment %')
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Percentage (%)')
    ax2.set_title('Containment Percentage Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Fire intensity
    ax3.plot(results['time_steps'], results['fire_intensity'], 'm-', label='Fire Intensity')
    ax3.set_xlabel('Time Step')
    ax3.set_ylabel('Burning Cells')
    ax3.set_title('Fire Intensity Over Time')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Metrics plot saved to {output_path}")


# Example usage
if __name__ == "__main__":
    print("Forest Fire Containment Simulation")
    print("=" * 50)
    
    # Example 1: Basic simulation with default parameters
    print("\nRunning Example 1: Basic Simulation")
    results = simulate(
        grid_size=50,  # Smaller grid for faster demo
        initial_fire_location=(25, 25),
        num_agents=5,
        wind_speed=25.0,
        wind_direction=45.0,
        num_time_steps=30,
        visualize=True,
        save_visualizations=True
    )
    
    # Save metrics plot
    plot_metrics(results)
    
    # Example 2: Larger simulation with more agents
    print("\nRunning Example 2: Larger Simulation")
    results2 = simulate(
        grid_size=100,
        initial_fire_location=(50, 50),
        num_agents=10,
        wind_speed=30.0,
        wind_direction=0.0,  # East wind
        num_time_steps=50,
        visualize=False,
        save_visualizations=True
    )
    
    # Save metrics for second example
    plot_metrics(results2, output_path="./output/metrics_example2.png")
    
    print("\nAll simulations complete!")
    print(f"Results saved to ./output/")
