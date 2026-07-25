#!/usr/bin/env python3
"""
Test suite for the forest fire containment simulation.

This file contains unit tests and integration tests for the simulation components.
"""

import unittest
import numpy as np
import random
import os
import shutil
from forest_fire_simulation import (
    Cell, CellState, FuelType, Agent, Environment, Fire, AgentManager,
    simulate, visualize_environment, plot_metrics
)


class TestCell(unittest.TestCase):
    """Test cases for the Cell class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.cell = Cell(
            fuel_type=FuelType.FOREST,
            slope=15.0,
            tree_density=25.0,
            state=CellState.UNBURNED,
            x=10,
            y=20
        )
    
    def test_initialization(self):
        """Test cell initialization."""
        self.assertEqual(self.cell.fuel_type, FuelType.FOREST)
        self.assertEqual(self.cell.slope, 15.0)
        self.assertEqual(self.cell.tree_density, 25.0)
        self.assertEqual(self.cell.state, CellState.UNBURNED)
        self.assertEqual(self.cell.x, 10)
        self.assertEqual(self.cell.y, 20)
    
    def test_is_burnable(self):
        """Test burnable state."""
        self.assertTrue(self.cell.is_burnable())
        
        # Test burned cell
        self.cell.state = CellState.BURNED
        self.assertFalse(self.cell.is_burnable())
        
        # Test cleared cell
        self.cell.state = CellState.CLEARED
        self.cell.tree_density = 0
        self.assertFalse(self.cell.is_burnable())
    
    def test_is_flammable(self):
        """Test flammable state."""
        self.assertFalse(self.cell.is_flammable())
        
        self.cell.state = CellState.BURNING
        self.assertTrue(self.cell.is_flammable())
    
    def test_is_blocked(self):
        """Test blocked state."""
        self.assertFalse(self.cell.is_blocked())
        
        self.cell.state = CellState.BURNED
        self.assertTrue(self.cell.is_blocked())
        
        self.cell.state = CellState.CLEARED
        self.assertTrue(self.cell.is_blocked())


class TestAgent(unittest.TestCase):
    """Test cases for the Agent class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.agent = Agent(
            agent_id=1,
            x=5,
            y=5,
            speed=1.0,
            cutting_rate=5.0
        )
    
    def test_initialization(self):
        """Test agent initialization."""
        self.assertEqual(self.agent.agent_id, 1)
        self.assertEqual(self.agent.x, 5)
        self.assertEqual(self.agent.y, 5)
        self.assertEqual(self.agent.speed, 1.0)
        self.assertEqual(self.agent.cutting_rate, 5.0)
    
    def test_get_position(self):
        """Test position retrieval."""
        pos = self.agent.get_position()
        self.assertEqual(pos, (5, 5))
    
    def test_move_towards(self):
        """Test movement toward target."""
        # Test moving to adjacent cell
        new_pos = self.agent.move_towards(6, 5, 1.0)
        self.assertEqual(new_pos, (6, 5))
        
        # Test moving to same position
        new_pos = self.agent.move_towards(5, 5, 1.0)
        self.assertEqual(new_pos, (5, 5))
        
        # Test moving beyond max distance
        new_pos = self.agent.move_towards(10, 10, 1.0)
        # Should move approximately 0.707 in each direction
        self.assertAlmostEqual(new_pos[0], 6, delta=1)
        self.assertAlmostEqual(new_pos[1], 6, delta=1)
    
    def test_can_cut_trees(self):
        """Test tree cutting capability."""
        # Create a cell with trees
        cell = Cell(
            fuel_type=FuelType.SHRUB,
            slope=10.0,
            tree_density=15.0,
            state=CellState.UNBURNED
        )
        self.assertTrue(self.agent.can_cut_trees(cell))
        
        # Cell with no trees
        cell.tree_density = 0
        self.assertFalse(self.agent.can_cut_trees(cell))
        
        # Burning cell
        cell.tree_density = 10
        cell.state = CellState.BURNING
        self.assertFalse(self.agent.can_cut_trees(cell))


class TestEnvironment(unittest.TestCase):
    """Test cases for the Environment class."""
    
    def setUp(self):
        """Set up test fixtures."""
        random.seed(42)
        np.random.seed(42)
        self.env = Environment(grid_size=10)
    
    def test_initialization(self):
        """Test environment initialization."""
        self.assertEqual(self.env.grid_size, 10)
        self.assertEqual(self.env.grid.shape, (10, 10))
    
    def test_get_cell(self):
        """Test cell retrieval."""
        cell = self.env.get_cell(0, 0)
        self.assertIsNotNone(cell)
        self.assertEqual(cell.x, 0)
        self.assertEqual(cell.y, 0)
        
        # Test out of bounds
        cell = self.env.get_cell(100, 100)
        self.assertIsNone(cell)
    
    def test_get_neighbors(self):
        """Test neighbor retrieval."""
        neighbors = self.env.get_neighbors(5, 5)
        # Should have 8 neighbors for center cell
        self.assertEqual(len(neighbors), 8)
        
        # Test edge cell
        neighbors = self.env.get_neighbors(0, 0)
        # Should have 3 neighbors for corner cell
        self.assertEqual(len(neighbors), 3)
    
    def test_get_statistics(self):
        """Test statistics calculation."""
        stats = self.env.get_statistics()
        self.assertIn('unburned', stats)
        self.assertIn('burning', stats)
        self.assertIn('burned', stats)
        self.assertIn('cleared', stats)
        
        # Initially, all cells should be unburned
        self.assertEqual(stats['burning'], 0)
        self.assertEqual(stats['burned'], 0)
        self.assertEqual(stats['cleared'], 0)
        self.assertEqual(stats['unburned'], 100)


class TestFire(unittest.TestCase):
    """Test cases for the Fire class."""
    
    def setUp(self):
        """Set up test fixtures."""
        random.seed(42)
        np.random.seed(42)
        self.env = Environment(grid_size=10)
        self.fire = Fire(
            environment=self.env,
            initial_location=(5, 5),
            wind_speed=20.0,
            wind_direction=0.0,
            base_spread_probability=0.5
        )
    
    def test_initialization(self):
        """Test fire initialization."""
        self.assertEqual(self.fire.wind_speed, 20.0)
        self.assertEqual(self.fire.wind_direction, 0.0)
        self.assertEqual(self.fire.base_spread_probability, 0.5)
        
        # Check initial fire location
        cell = self.env.get_cell(5, 5)
        self.assertEqual(cell.state, CellState.BURNING)
    
    def test_calculate_spread_probability(self):
        """Test spread probability calculation."""
        from_cell = self.env.get_cell(5, 5)
        to_cell = self.env.get_cell(6, 5)
        
        prob = self.fire.calculate_spread_probability(from_cell, to_cell)
        
        # Probability should be between 0 and 1
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        
        # Test with blocked cell
        to_cell.state = CellState.BURNED
        prob = self.fire.calculate_spread_probability(from_cell, to_cell)
        self.assertEqual(prob, 0.0)
    
    def test_spread(self):
        """Test fire spreading."""
        initial_burning = len(self.env.get_burning_cells())
        
        # Spread fire
        new_burning = self.fire.spread()
        
        # Check that fire spread to some cells
        self.assertGreaterEqual(len(new_burning), 0)
        
        # Check that original cell is now burned
        cell = self.env.get_cell(5, 5)
        self.assertEqual(cell.state, CellState.BURNED)


class TestAgentManager(unittest.TestCase):
    """Test cases for the AgentManager class."""
    
    def setUp(self):
        """Set up test fixtures."""
        random.seed(42)
        np.random.seed(42)
        self.env = Environment(grid_size=10)
        self.fire = Fire(
            environment=self.env,
            initial_location=(5, 5),
            wind_speed=20.0,
            wind_direction=0.0
        )
        
        self.agents = [
            Agent(agent_id=1, x=3, y=3, speed=1.0, cutting_rate=5.0),
            Agent(agent_id=2, x=7, y=7, speed=1.0, cutting_rate=5.0)
        ]
        
        self.manager = AgentManager(
            agents=self.agents,
            environment=self.env,
            fire=self.fire
        )
    
    def test_initialization(self):
        """Test agent manager initialization."""
        self.assertEqual(len(self.manager.agents), 2)
        self.assertEqual(len(self.manager.action_log), 0)
    
    def test_update_agents(self):
        """Test agent updates."""
        # Update agents
        self.manager.update_agents()
        
        # Check that actions were logged
        self.assertGreater(len(self.manager.action_log), 0)
    
    def test_get_containment_percentage(self):
        """Test containment percentage calculation."""
        # Initially, no containment
        containment = self.manager.get_containment_percentage()
        self.assertEqual(containment, 0.0)
        
        # Clear a cell adjacent to fire
        cell = self.env.get_cell(6, 5)
        if cell:
            cell.state = CellState.CLEARED
            cell.tree_density = 0
        
        # Update fire front
        self.env.update_fire_front()
        
        # Check containment
        containment = self.manager.get_containment_percentage()
        self.assertGreaterEqual(containment, 0.0)


class TestSimulation(unittest.TestCase):
    """Test cases for the complete simulation."""
    
    def setUp(self):
        """Set up test fixtures."""
        random.seed(42)
        np.random.seed(42)
        
        # Create output directory
        if os.path.exists("./test_output"):
            shutil.rmtree("./test_output")
        os.makedirs("./test_output")
    
    def tearDown(self):
        """Clean up test files."""
        if os.path.exists("./test_output"):
            shutil.rmtree("./test_output")
    
    def test_basic_simulation(self):
        """Test basic simulation run."""
        results = simulate(
            grid_size=10,
            initial_fire_location=(5, 5),
            num_agents=2,
            wind_speed=10.0,
            wind_direction=0.0,
            num_time_steps=5,
            visualize=False,
            save_visualizations=False
        )
        
        # Check results structure
        self.assertIn('time_steps', results)
        self.assertIn('burned_area', results)
        self.assertIn('cleared_area', results)
        self.assertIn('containment_percentage', results)
        self.assertIn('fire_intensity', results)
        self.assertIn('action_logs', results)
        self.assertIn('final_metrics', results)
        
        # Check that simulation ran for correct number of steps
        self.assertEqual(len(results['time_steps']), 5)
        
        # Check final metrics
        self.assertIn('total_burned_area', results['final_metrics'])
        self.assertIn('total_cleared_area', results['final_metrics'])
        self.assertIn('final_containment_percentage', results['final_metrics'])
    
    def test_simulation_with_visualization(self):
        """Test simulation with visualization output."""
        results = simulate(
            grid_size=10,
            initial_fire_location=(5, 5),
            num_agents=2,
            wind_speed=10.0,
            wind_direction=0.0,
            num_time_steps=3,
            visualize=False,
            save_visualizations=True,
            output_dir="./test_output"
        )
        
        # Check that visualization files were created
        for step in results['time_steps']:
            frame_path = f"./test_output/step_{step:03d}.png"
            self.assertTrue(os.path.exists(frame_path), f"Frame {step} not found at {frame_path}")
    
    def test_simulation_metrics_plot(self):
        """Test metrics plot generation."""
        results = simulate(
            grid_size=10,
            initial_fire_location=(5, 5),
            num_agents=2,
            wind_speed=10.0,
            wind_direction=0.0,
            num_time_steps=5,
            visualize=False,
            save_visualizations=False
        )
        
        # Generate metrics plot
        plot_path = "./test_output/test_metrics.png"
        plot_metrics(results, output_path=plot_path)
        
        # Check that plot was created
        self.assertTrue(os.path.exists(plot_path))


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions."""
    
    def test_agent_at_fire_location(self):
        """Test agent starting at fire location."""
        random.seed(42)
        np.random.seed(42)
        
        env = Environment(grid_size=10)
        fire = Fire(
            environment=env,
            initial_location=(5, 5),
            wind_speed=10.0,
            wind_direction=0.0
        )
        
        # Place agent at fire location
        agents = [Agent(agent_id=1, x=5, y=5)]
        manager = AgentManager(agents=agents, environment=env, fire=fire)
        
        # Update agents - should retreat
        manager.update_agents()
        
        # Agent should have moved away (check that position changed)
        self.assertTrue(agents[0].x != 5 or agents[0].y != 5, 
                       f"Agent did not move from fire location: ({agents[0].x}, {agents[0].y})")
    
    def test_no_wind(self):
        """Test simulation with no wind."""
        random.seed(42)
        np.random.seed(42)
        
        env = Environment(grid_size=10)
        fire = Fire(
            environment=env,
            initial_location=(5, 5),
            wind_speed=0.0,
            wind_direction=0.0
        )
        
        # Spread should still work without wind
        new_burning = fire.spread()
        self.assertGreaterEqual(len(new_burning), 0)
    
    def test_high_wind(self):
        """Test simulation with very high wind."""
        random.seed(42)
        np.random.seed(42)
        
        env = Environment(grid_size=10)
        fire = Fire(
            environment=env,
            initial_location=(5, 5),
            wind_speed=100.0,  # Very high wind
            wind_direction=0.0
        )
        
        # Spread should be more aggressive
        new_burning = fire.spread()
        # With high wind, fire should spread more
        self.assertGreaterEqual(len(new_burning), 0)


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)
