#!/usr/bin/env python3
"""
Example usage scripts for the forest fire containment simulation.

This file contains various example scenarios demonstrating different aspects
of the simulation system.
"""

from forest_fire_simulation import (
    simulate, Environment, Fire, Agent, AgentManager, 
    Cell, CellState, FuelType, visualize_environment, plot_metrics
)
import random
import numpy as np
import os
import shutil


def setup_output_directory():
    """Set up output directory for examples."""
    output_dir = "./examples_output"
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    return output_dir


def example_1_basic_simulation():
    """
    Example 1: Basic Forest Fire Simulation
    
    Demonstrates a simple forest fire with a few agents trying to contain it.
    """
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Forest Fire Simulation")
    print("="*60)
    
    output_dir = setup_output_directory()
    
    results = simulate(
        grid_size=50,
        initial_fire_location=(25, 25),
        num_agents=5,
        wind_speed=20.0,
        wind_direction=45.0,  # Northeast wind
        base_spread_probability=0.5,
        num_time_steps=40,
        visualize=True,
        save_visualizations=True,
        output_dir=f"{output_dir}/example1"
    )
    
    # Save metrics
    plot_metrics(results, output_path=f"{output_dir}/example1/metrics.png")
    
    print(f"\nExample 1 Results:")
    print(f"  Total Burned Area: {results['final_metrics']['total_burned_area']} cells")
    print(f"  Total Cleared Area: {results['final_metrics']['total_cleared_area']} cells")
    print(f"  Final Containment: {results['final_metrics']['final_containment_percentage']:.1f}%")
    print(f"  Output saved to: {output_dir}/example1/")


def example_2_high_wind_scenario():
    """
    Example 2: High Wind Scenario
    
    Demonstrates fire spread with strong winds, making containment more difficult.
    """
    print("\n" + "="*60)
    print("EXAMPLE 2: High Wind Scenario")
    print("="*60)
    
    output_dir = setup_output_directory()
    
    results = simulate(
        grid_size=60,
        initial_fire_location=(30, 30),
        num_agents=8,
        wind_speed=50.0,  # Strong wind
        wind_direction=0.0,  # East wind
        base_spread_probability=0.6,
        num_time_steps=30,
        visualize=True,
        save_visualizations=True,
        output_dir=f"{output_dir}/example2"
    )
    
    plot_metrics(results, output_path=f"{output_dir}/example2/metrics.png")
    
    print(f"\nExample 2 Results:")
    print(f"  Total Burned Area: {results['final_metrics']['total_burned_area']} cells")
    print(f"  Total Cleared Area: {results['final_metrics']['total_cleared_area']} cells")
    print(f"  Final Containment: {results['final_metrics']['final_containment_percentage']:.1f}%")
    print(f"  Note: Strong east wind makes fire spread faster to the east")
    print(f"  Output saved to: {output_dir}/example2/")


def example_3_many_agents():
    """
    Example 3: Many Agents Scenario
    
    Demonstrates effective containment with a large number of agents.
    """
    print("\n" + "="*60)
    print("EXAMPLE 3: Many Agents Scenario")
    print("="*60)
    
    output_dir = setup_output_directory()
    
    results = simulate(
        grid_size=50,
        initial_fire_location=(25, 25),
        num_agents=15,  # Many agents
        wind_speed=15.0,
        wind_direction=90.0,  # North wind
        base_spread_probability=0.4,
        num_time_steps=30,
        agent_cutting_rate=8.0,  # Faster cutting
        visualize=True,
        save_visualizations=True,
        output_dir=f"{output_dir}/example3"
    )
    
    plot_metrics(results, output_path=f"{output_dir}/example3/metrics.png")
    
    print(f"\nExample 3 Results:")
    print(f"  Total Burned Area: {results['final_metrics']['total_burned_area']} cells")
    print(f"  Total Cleared Area: {results['final_metrics']['total_cleared_area']} cells")
    print(f"  Final Containment: {results['final_metrics']['final_containment_percentage']:.1f}%")
    print(f"  Note: Many agents with fast cutting should contain fire effectively")
    print(f"  Output saved to: {output_dir}/example3/")


def example_4_custom_environment():
    """
    Example 4: Custom Environment Setup
    
    Demonstrates creating a custom environment with specific terrain features.
    """
    print("\n" + "="*60)
    print("EXAMPLE 4: Custom Environment")
    print("="*60)
    
    output_dir = setup_output_directory()
    
    # Create custom environment
    random.seed(123)  # For reproducibility
    np.random.seed(123)
    
    env = Environment(grid_size=40)
    
    # Set up specific terrain features
    # Left side: Forest with steep slope
    for x in range(20):
        for y in range(40):
            env.grid[x, y] = Cell(
                fuel_type=FuelType.FOREST,
                slope=random.uniform(20, 40),
                tree_density=random.uniform(30, 50),
                state=CellState.UNBURNED,
                x=x,
                y=y
            )
    
    # Right side: Grass with flat terrain
    for x in range(20, 40):
        for y in range(40):
            env.grid[x, y] = Cell(
                fuel_type=FuelType.GRASS,
                slope=random.uniform(0, 10),
                tree_density=random.uniform(0, 10),
                state=CellState.UNBURNED,
                x=x,
                y=y
            )
    
    # Initialize fire in the forest area
    fire = Fire(
        environment=env,
        initial_location=(10, 20),
        wind_speed=25.0,
        wind_direction=0.0,  # East wind (toward grass area)
        base_spread_probability=0.5
    )
    
    # Place agents strategically
    agents = [
        Agent(agent_id=1, x=15, y=20, speed=1.0, cutting_rate=6.0),
        Agent(agent_id=2, x=10, y=15, speed=1.0, cutting_rate=6.0),
        Agent(agent_id=3, x=10, y=25, speed=1.0, cutting_rate=6.0),
        Agent(agent_id=4, x=5, y=20, speed=1.0, cutting_rate=6.0),
    ]
    
    # Run simulation
    agent_manager = AgentManager(agents=agents, environment=env, fire=fire)
    
    # Manual simulation loop for this example
    results = {
        'time_steps': [],
        'burned_area': [],
        'cleared_area': [],
        'containment_percentage': [],
        'fire_intensity': [],
        'action_logs': []
    }
    
    for time_step in range(25):
        # Spread fire
        fire.spread()
        
        # Update agents
        agent_manager.update_agents()
        
        # Record metrics
        stats = env.get_statistics()
        containment = agent_manager.get_containment_percentage()
        
        results['time_steps'].append(time_step + 1)
        results['burned_area'].append(stats['burned'])
        results['cleared_area'].append(stats['cleared'])
        results['containment_percentage'].append(containment)
        results['fire_intensity'].append(fire.get_fire_intensity())
        results['action_logs'].append(agent_manager.get_action_log().copy())
        
        # Visualize every 5 steps
        if (time_step + 1) % 5 == 0:
            fig = visualize_environment(
                environment=env,
                agents=agents,
                time_step=time_step + 1
            )
            fig.savefig(f"{output_dir}/example4/step_{time_step+1:03d}.png", 
                       dpi=150, bbox_inches='tight')
            plt.close(fig)
    
    # Save final visualization
    fig = visualize_environment(
        environment=env,
        agents=agents,
        time_step=25
    )
    fig.savefig(f"{output_dir}/example4/final_state.png", 
               dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Save metrics
    plot_metrics(results, output_path=f"{output_dir}/example4/metrics.png")
    
    print(f"\nExample 4 Results:")
    print(f"  Total Burned Area: {stats['burned']} cells")
    print(f"  Total Cleared Area: {stats['cleared']} cells")
    print(f"  Final Containment: {containment:.1f}%")
    print(f"  Note: Fire spreads from forest to grass area with east wind")
    print(f"  Output saved to: {output_dir}/example4/")


def example_5_comparison_study():
    """
    Example 5: Comparison Study
    
    Compares different scenarios to show the effect of various parameters.
    """
    print("\n" + "="*60)
    print("EXAMPLE 5: Parameter Comparison Study")
    print("="*60)
    
    output_dir = setup_output_directory()
    
    scenarios = [
        {
            'name': 'Low Wind',
            'wind_speed': 5.0,
            'wind_direction': 0.0,
            'num_agents': 5
        },
        {
            'name': 'High Wind',
            'wind_speed': 40.0,
            'wind_direction': 0.0,
            'num_agents': 5
        },
        {
            'name': 'Many Agents',
            'wind_speed': 20.0,
            'wind_direction': 0.0,
            'num_agents': 15
        },
        {
            'name': 'Few Agents',
            'wind_speed': 20.0,
            'wind_direction': 0.0,
            'num_agents': 2
        }
    ]
    
    comparison_results = {}
    
    for scenario in scenarios:
        print(f"\nRunning scenario: {scenario['name']}")
        
        results = simulate(
            grid_size=50,
            initial_fire_location=(25, 25),
            num_agents=scenario['num_agents'],
            wind_speed=scenario['wind_speed'],
            wind_direction=scenario['wind_direction'],
            base_spread_probability=0.5,
            num_time_steps=30,
            visualize=False,
            save_visualizations=False
        )
        
        comparison_results[scenario['name']] = {
            'burned_area': results['final_metrics']['total_burned_area'],
            'cleared_area': results['final_metrics']['total_cleared_area'],
            'containment': results['final_metrics']['final_containment_percentage']
        }
    
    # Print comparison
    print("\n" + "-"*60)
    print("COMPARISON RESULTS:")
    print("-"*60)
    print(f"{'Scenario':<15} {'Burned':<10} {'Cleared':<10} {'Containment':<12}")
    print("-"*60)
    
    for name, metrics in comparison_results.items():
        print(f"{name:<15} {metrics['burned_area']:<10} {metrics['cleared_area']:<10} {metrics['containment']:<12.1f}%")
    
    # Save comparison to file
    with open(f"{output_dir}/comparison_results.txt", 'w') as f:
        f.write("Forest Fire Containment Simulation - Parameter Comparison\n")
        f.write("="*60 + "\n\n")
        f.write(f"{'Scenario':<15} {'Burned':<10} {'Cleared':<10} {'Containment':<12}\n")
        f.write("-"*60 + "\n")
        
        for name, metrics in comparison_results.items():
            f.write(f"{name:<15} {metrics['burned_area']:<10} {metrics['cleared_area']:<10} {metrics['containment']:<12.1f}%\n")
    
    print(f"\nComparison results saved to: {output_dir}/comparison_results.txt")


def example_6_interactive_demo():
    """
    Example 6: Interactive Demonstration
    
    Provides an interactive way to explore the simulation with user input.
    """
    print("\n" + "="*60)
    print("EXAMPLE 6: Interactive Demo")
    print("="*60)
    
    print("\nThis example allows you to customize simulation parameters.")
    print("Enter values or press Enter to use defaults.\n")
    
    # Get user input
    try:
        grid_size = int(input("Grid size (10-100, default 50): ") or 50)
        grid_size = max(10, min(100, grid_size))
        
        fire_x = int(input("Initial fire X (default 25): ") or 25)
        fire_y = int(input("Initial fire Y (default 25): ") or 25)
        
        num_agents = int(input("Number of agents (1-20, default 5): ") or 5)
        num_agents = max(1, min(20, num_agents))
        
        wind_speed = float(input("Wind speed (km/h, default 20): ") or 20)
        wind_direction = float(input("Wind direction (degrees, default 45): ") or 45)
        
        num_steps = int(input("Number of time steps (1-100, default 30): ") or 30)
        num_steps = max(1, min(100, num_steps))
        
        visualize = input("Show visualizations? (y/n, default y): ").lower()
        visualize = visualize != 'n'
        
    except ValueError:
        print("Invalid input. Using defaults.")
        grid_size = 50
        fire_x = 25
        fire_y = 25
        num_agents = 5
        wind_speed = 20.0
        wind_direction = 45.0
        num_steps = 30
        visualize = True
    
    print(f"\nRunning simulation with:")
    print(f"  Grid size: {grid_size}x{grid_size}")
    print(f"  Fire location: ({fire_x}, {fire_y})")
    print(f"  Agents: {num_agents}")
    print(f"  Wind: {wind_speed} km/h at {wind_direction}°")
    print(f"  Time steps: {num_steps}")
    print(f"  Visualizations: {'Yes' if visualize else 'No'}")
    
    # Run simulation
    results = simulate(
        grid_size=grid_size,
        initial_fire_location=(fire_x, fire_y),
        num_agents=num_agents,
        wind_speed=wind_speed,
        wind_direction=wind_direction,
        num_time_steps=num_steps,
        visualize=visualize,
        save_visualizations=False
    )
    
    # Display results
    print("\n" + "="*60)
    print("SIMULATION RESULTS")
    print("="*60)
    print(f"Total Burned Area: {results['final_metrics']['total_burned_area']} cells")
    print(f"Total Cleared Area: {results['final_metrics']['total_cleared_area']} cells")
    print(f"Final Containment: {results['final_metrics']['final_containment_percentage']:.1f}%")
    print(f"Fire Status: {'EXTINGUISHED' if results['final_metrics']['final_fire_intensity'] == 0 else 'ACTIVE'}")
    
    # Show action log summary
    total_actions = sum(len(log) for log in results['action_logs'])
    print(f"Total Agent Actions: {total_actions}")


def run_all_examples():
    """Run all example scenarios."""
    print("\n" + "="*60)
    print("RUNNING ALL EXAMPLES")
    print("="*60)
    
    # Set up output directory
    output_dir = setup_output_directory()
    
    try:
        example_1_basic_simulation()
        example_2_high_wind_scenario()
        example_3_many_agents()
        example_4_custom_environment()
        example_5_comparison_study()
        
        print("\n" + "="*60)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY")
        print("="*60)
        print(f"All outputs saved to: {output_dir}/")
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import sys
    import matplotlib.pyplot as plt
    
    # Check if specific example requested
    if len(sys.argv) > 1:
        example_num = sys.argv[1]
        
        if example_num == "1":
            example_1_basic_simulation()
        elif example_num == "2":
            example_2_high_wind_scenario()
        elif example_num == "3":
            example_3_many_agents()
        elif example_num == "4":
            example_4_custom_environment()
        elif example_num == "5":
            example_5_comparison_study()
        elif example_num == "6" or example_num == "interactive":
            example_6_interactive_demo()
        elif example_num == "all":
            run_all_examples()
        else:
            print(f"Unknown example: {example_num}")
            print("Usage: python examples.py [1|2|3|4|5|6|all]")
            print("  1: Basic simulation")
            print("  2: High wind scenario")
            print("  3: Many agents scenario")
            print("  4: Custom environment")
            print("  5: Comparison study")
            print("  6: Interactive demo")
            print("  all: Run all examples")
    else:
        # Run interactive demo by default
        example_6_interactive_demo()
