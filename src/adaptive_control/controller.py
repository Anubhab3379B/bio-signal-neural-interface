"""
Adaptive Control Logic Module (O6)

This module implements adaptive control logic for prosthetic/assistive systems.
It demonstrates:
- Control loops that adapt over time
- Learning-based control
- Rule-based control (for comparison)
- Stability and convergence monitoring

Hardware is explicitly out of scope - this is simulation only.
"""

# Import necessary libraries
import numpy as np  # Numerical operations
import torch  # PyTorch for neural networks
import torch.nn as nn  # Neural network modules
import torch.optim as optim  # Optimizers
from typing import List, Dict, Tuple, Optional, Callable  # Type hints
from collections import deque  # For history tracking


class PIDController:
    """
    PID (Proportional-Integral-Derivative) Controller.
    
    This is a classic rule-based controller used as a baseline for comparison
    with learning-based approaches.
    
    PID control equation:
        u(t) = Kp * e(t) + Ki * integral(e(t)) + Kd * derivative(e(t))
    
    where:
        u(t) = control output
        e(t) = error (desired - actual)
        Kp, Ki, Kd = tunable gains
    """
    
    def __init__(self, kp: float = 1.0, ki: float = 0.1, kd: float = 0.05,
                 output_limits: Tuple[float, float] = (-1.0, 1.0)):
        """
        Initialize PID controller.
        
        Args:
            kp: Proportional gain (responds to current error)
            ki: Integral gain (responds to accumulated error)
            kd: Derivative gain (responds to rate of error change)
            output_limits: Tuple of (min, max) for control output
        """
        # Store gains
        self.kp = kp  # Proportional gain
        self.ki = ki  # Integral gain
        self.kd = kd  # Derivative gain
        
        # Store output limits
        self.output_min, self.output_max = output_limits
        
        # Initialize state variables
        self.integral = 0.0  # Accumulated error
        self.prev_error = 0.0  # Previous error (for derivative)
        self.prev_time = 0.0  # Previous time step
        
        # Track control history
        self.control_history = []
        self.error_history = []
    
    def compute(self, setpoint: float, measurement: float, 
                current_time: float) -> float:
        """
        Compute control output.
        
        Args:
            setpoint: Desired value (target)
            measurement: Current measured value (actual)
            current_time: Current time in seconds
        
        Returns:
            Control output (e.g., motor command)
        """
        # Calculate error: how far are we from the target?
        error = setpoint - measurement
        
        # Calculate time step (dt)
        dt = current_time - self.prev_time
        if dt <= 0:
            dt = 0.001  # Avoid division by zero, use small default
        
        # ==== PROPORTIONAL TERM ====
        # Responds to current error
        # Large error -> large correction
        p_term = self.kp * error
        
        # ==== INTEGRAL TERM ====
        # Responds to accumulated error over time
        # Eliminates steady-state error
        # Accumulate error (trapezoidal integration)
        self.integral += error * dt
        i_term = self.ki * self.integral
        
        # ==== DERIVATIVE TERM ====
        # Responds to rate of change of error
        # Provides damping, prevents overshoot
        derivative = (error - self.prev_error) / dt
        d_term = self.kd * derivative
        
        # Compute total control output
        output = p_term + i_term + d_term
        
        # Apply output limits (saturation)
        # This prevents the controller from commanding impossible values
        output = np.clip(output, self.output_min, self.output_max)
        
        # Update state for next iteration
        self.prev_error = error
        self.prev_time = current_time
        
        # Record history
        self.control_history.append(output)
        self.error_history.append(abs(error))
        
        # Return control output
        return output
    
    def reset(self):
        """Reset controller state."""
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = 0.0
        self.control_history = []
        self.error_history = []
    
    def get_stats(self) -> Dict:
        """Get controller performance statistics."""
        if len(self.error_history) == 0:
            return {}
        
        return {
            'mean_error': np.mean(self.error_history),
            'max_error': np.max(self.error_history),
            'final_error': self.error_history[-1],
            'settling_time': self._estimate_settling_time()
        }
    
    def _estimate_settling_time(self, threshold: float = 0.02) -> Optional[int]:
        """
        Estimate settling time: when error stays below threshold.
        
        Args:
            threshold: Error threshold for "settled"
        
        Returns:
            Number of steps to settle, or None if not settled
        """
        # Find first point where error drops below threshold and stays there
        for i, error in enumerate(self.error_history):
            # Check if all subsequent errors are below threshold
            if all(e < threshold for e in self.error_history[i:]):
                return i
        return None  # Not settled yet


class NeuralController(nn.Module):
    """
    Learning-based neural network controller.
    
    This controller learns the optimal control policy through experience.
    It can adapt to changing conditions and learn complex control strategies.
    """
    
    def __init__(self, state_dim: int = 4, action_dim: int = 1):
        """
        Initialize neural controller.
        
        Args:
            state_dim: Dimension of state vector (e.g., [position, velocity, target, error])
            action_dim: Dimension of action/control output
        """
        super(NeuralController, self).__init__()
        
        # Store dimensions
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Define neural network layers
        # Architecture: state -> hidden1 -> hidden2 -> action
        self.fc1 = nn.Linear(state_dim, 64)  # First hidden layer
        self.fc2 = nn.Linear(64, 64)  # Second hidden layer
        self.fc3 = nn.Linear(64, action_dim)  # Output layer
        
        # Activation function
        self.relu = nn.ReLU()
        
        # Use tanh for output to bound actions to [-1, 1]
        self.tanh = nn.Tanh()
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: state -> action.
        
        Args:
            state: State tensor of shape (batch_size, state_dim)
        
        Returns:
            Action tensor of shape (batch_size, action_dim)
        """
        # Pass through network
        x = self.relu(self.fc1(state))  # First hidden layer
        x = self.relu(self.fc2(x))  # Second hidden layer
        action = self.tanh(self.fc3(x))  # Output with tanh activation
        
        return action


class AdaptiveControlSystem:
    """
    Main adaptive control system that combines learning and rule-based control.
    
    This system can:
    - Use PID controller as baseline
    - Train a neural controller through experience
    - Switch between or blend controllers
    - Monitor stability and convergence
    """
    
    def __init__(self, state_dim: int = 4, action_dim: int = 1,
                 use_neural: bool = True):
        """
        Initialize adaptive control system.
        
        Args:
            state_dim: Dimension of state vector
            action_dim: Dimension of control output
            use_neural: Whether to use neural controller (vs PID only)
        """
        # Create PID controller (rule-based baseline)
        self.pid_controller = PIDController(kp=1.0, ki=0.1, kd=0.05)
        
        # Create neural controller (learning-based)
        self.use_neural = use_neural
        if use_neural:
            self.neural_controller = NeuralController(state_dim, action_dim)
            self.optimizer = optim.Adam(self.neural_controller.parameters(), lr=0.001)
        
        # Tracking and monitoring
        self.control_mode = 'pid'  # Current mode: 'pid', 'neural', or 'blend'
        self.performance_history = []
        self.stability_metrics = []
        
        # Experience buffer for learning
        self.experience_buffer = deque(maxlen=1000)
    
    def compute_control(self, state: np.ndarray, setpoint: float,
                       current_time: float, mode: Optional[str] = None) -> float:
        """
        Compute control output using specified mode.
        
        Args:
            state: Current state [position, velocity, target, error]
            setpoint: Desired value
            current_time: Current time
            mode: Control mode ('pid', 'neural', 'blend', or None for auto)
        
        Returns:
            Control output
        """
        # Use specified mode or default
        if mode is not None:
            self.control_mode = mode
        
        # Extract current measurement from state
        # Assume state = [position, velocity, setpoint, error]
        measurement = state[0]  # Current position
        
        # Compute control based on mode
        if self.control_mode == 'pid':
            # Use PID controller
            control = self.pid_controller.compute(setpoint, measurement, current_time)
        
        elif self.control_mode == 'neural' and self.use_neural:
            # Use neural controller
            state_tensor = torch.FloatTensor(state).unsqueeze(0)  # Add batch dim
            
            self.neural_controller.eval()
            with torch.no_grad():
                action_tensor = self.neural_controller(state_tensor)
                control = action_tensor.item()  # Extract scalar
            self.neural_controller.train()
        
        elif self.control_mode == 'blend' and self.use_neural:
            # Blend both controllers
            # Get PID output
            pid_output = self.pid_controller.compute(setpoint, measurement, current_time)
            
            # Get neural output
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            self.neural_controller.eval()
            with torch.no_grad():
                neural_output = self.neural_controller(state_tensor).item()
            self.neural_controller.train()
            
            # Blend with 50-50 weighting (can be adaptive)
            control = 0.5 * pid_output + 0.5 * neural_output
        
        else:
            # Fallback to PID
            control = self.pid_controller.compute(setpoint, measurement, current_time)
        
        return control
    
    def learn_from_experience(self, state: np.ndarray, action: float,
                             reward: float, next_state: np.ndarray) -> Optional[float]:
        """
        Learn from experience using supervised learning approach.
        
        The neural controller learns to predict actions that lead to high rewards.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received (higher = better)
            next_state: Resulting state
        
        Returns:
            Loss value if learning occurred, None otherwise
        """
        if not self.use_neural:
            return None
        
        # Store experience
        self.experience_buffer.append((state, action, reward, next_state))
        
        # Only train if we have enough experiences
        if len(self.experience_buffer) < 64:
            return None
        
        # Sample a batch of experiences
        indices = np.random.choice(len(self.experience_buffer), 32, replace=False)
        batch = [self.experience_buffer[i] for i in indices]
        
        # Extract components
        states = np.array([exp[0] for exp in batch])
        actions = np.array([exp[1] for exp in batch])
        rewards = np.array([exp[2] for exp in batch])
        
        # Convert to tensors
        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.FloatTensor(actions).unsqueeze(1)  # Add action dim
        rewards_tensor = torch.FloatTensor(rewards).unsqueeze(1)
        
        # Forward pass
        predicted_actions = self.neural_controller(states_tensor)
        
        # Loss: We want the neural controller to output actions similar to
        # those that received high rewards
        # Weight the MSE loss by the reward (higher reward = more influence)
        reward_weights = (rewards_tensor - rewards_tensor.min()) / (rewards_tensor.max() - rewards_tensor.min() + 1e-8)
        loss = torch.mean(reward_weights * (predicted_actions - actions_tensor) ** 2)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def monitor_stability(self, state_history: List[np.ndarray]) -> Dict:
        """
        Monitor system stability based on state history.
        
        Stability indicators:
        - Lyapunov stability: states remain bounded
        - Convergence: error decreases over time
        - Oscillations: check for sustained oscillations
        
        Args:
            state_history: List of recent states
        
        Returns:
            Dictionary of stability metrics
        """
        if len(state_history) < 10:
            return {'stable': True, 'converging': False, 'oscillating': False}
        
        # Extract error component from states (assuming state[3] is error)
        errors = np.array([state[3] for state in state_history])
        
        # Check boundedness: are states staying within reasonable limits?
        max_error = np.max(np.abs(errors))
        is_bounded = max_error < 10.0  # Threshold for boundedness
        
        # Check convergence: is error decreasing?
        # Compare recent errors to earlier errors
        recent_error = np.mean(np.abs(errors[-10:]))
        earlier_error = np.mean(np.abs(errors[:10]))
        is_converging = recent_error < earlier_error
        
        # Check for oscillations: look for regular zero crossings
        zero_crossings = np.sum(np.diff(np.sign(errors)) != 0)
        oscillation_rate = zero_crossings / len(errors)
        is_oscillating = oscillation_rate > 0.3  # More than 30% zero crossings
        
        # Overall stability: bounded and not heavily oscillating
        is_stable = is_bounded and not is_oscillating
        
        metrics = {
            'stable': is_stable,
            'converging': is_converging,
            'oscillating': is_oscillating,
            'max_error': max_error,
            'oscillation_rate': oscillation_rate,
            'recent_mean_error': recent_error
        }
        
        self.stability_metrics.append(metrics)
        
        return metrics
    
    def compare_controllers(self, test_states: List[np.ndarray],
                           setpoints: List[float],
                           times: List[float]) -> Dict:
        """
        Compare PID and neural controller performance.
        
        Args:
            test_states: List of test states
            setpoints: List of setpoints for each state
            times: List of time values
        
        Returns:
            Comparison results
        """
        # Reset controllers
        self.pid_controller.reset()
        
        # Test PID controller
        pid_errors = []
        for state, setpoint, time in zip(test_states, setpoints, times):
            control = self.compute_control(state, setpoint, time, mode='pid')
            error = abs(setpoint - state[0])
            pid_errors.append(error)
        
        # Test neural controller (if available)
        neural_errors = []
        if self.use_neural:
            for state, setpoint, time in zip(test_states, setpoints, times):
                control = self.compute_control(state, setpoint, time, mode='neural')
                error = abs(setpoint - state[0])
                neural_errors.append(error)
        
        # Compute statistics
        comparison = {
            'pid': {
                'mean_error': np.mean(pid_errors),
                'max_error': np.max(pid_errors),
                'std_error': np.std(pid_errors)
            }
        }
        
        if neural_errors:
            comparison['neural'] = {
                'mean_error': np.mean(neural_errors),
                'max_error': np.max(neural_errors),
                'std_error': np.std(neural_errors)
            }
            
            # Determine winner
            if comparison['neural']['mean_error'] < comparison['pid']['mean_error']:
                comparison['winner'] = 'neural'
            else:
                comparison['winner'] = 'pid'
        
        return comparison


# Simulation environment for testing
class SimpleSystem:
    """
    Simple 1D dynamic system for testing controllers.
    
    Dynamics: position += velocity * dt
              velocity += (control - damping * velocity) * dt
    """
    
    def __init__(self, initial_position: float = 0.0, damping: float = 0.1):
        """Initialize the system."""
        self.position = initial_position
        self.velocity = 0.0
        self.damping = damping
    
    def step(self, control: float, dt: float = 0.1):
        """
        Simulate one time step.
        
        Args:
            control: Control input (force/acceleration)
            dt: Time step size
        """
        # Update velocity based on control and damping
        # damping provides resistance proportional to velocity
        self.velocity += (control - self.damping * self.velocity) * dt
        
        # Update position based on velocity
        self.position += self.velocity * dt
    
    def get_state(self, setpoint: float) -> np.ndarray:
        """
        Get current state vector.
        
        Args:
            setpoint: Current target position
        
        Returns:
            State vector [position, velocity, setpoint, error]
        """
        error = setpoint - self.position
        return np.array([self.position, self.velocity, setpoint, error])


# Example usage
if __name__ == "__main__":
    print("=" * 60)
    print("Adaptive Control Logic Demo")
    print("=" * 60)
    
    # Set random seed
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 1. Create control system
    print("\n1. Creating adaptive control system...")
    control_system = AdaptiveControlSystem(state_dim=4, action_dim=1, use_neural=True)
    print("   System created with PID and Neural controllers")
    
    # 2. Create simulated system
    print("\n2. Creating simulated system...")
    system = SimpleSystem(initial_position=0.0, damping=0.1)
    
    # 3. Test PID controller
    print("\n3. Testing PID controller...")
    setpoint = 1.0  # Target position
    simulation_time = 10.0  # seconds
    dt = 0.1  # time step
    steps = int(simulation_time / dt)
    
    system.position = 0.0  # Reset
    system.velocity = 0.0
    control_system.pid_controller.reset()
    
    for i in range(steps):
        current_time = i * dt
        state = system.get_state(setpoint)
        control = control_system.compute_control(state, setpoint, current_time, mode='pid')
        system.step(control, dt)
    
    pid_stats = control_system.pid_controller.get_stats()
    print(f"   PID Performance:")
    print(f"      Mean error: {pid_stats['mean_error']:.4f}")
    print(f"      Settling time: {pid_stats['settling_time']} steps")
    
    # 4. Train neural controller
    print("\n4. Training neural controller...")
    for epoch in range(50):
        system.position = np.random.uniform(-0.5, 0.5)  # Random start
        system.velocity = 0.0
        
        for i in range(20):
            current_time = i * dt
            state = system.get_state(setpoint)
            
            # Use PID as teacher for first epochs, then explore
            if epoch < 20:
                action = control_system.compute_control(state, setpoint, current_time, mode='pid')
            else:
                action = control_system.compute_control(state, setpoint, current_time, mode='neural')
            
            # Take action
            system.step(action, dt)
            next_state = system.get_state(setpoint)
            
            # Compute reward (negative of squared error)
            reward = -next_state[3] ** 2
            
            # Learn
            loss = control_system.learn_from_experience(state, action, reward, next_state)
        
        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1}/50 complete")
    
    # 5. Compare controllers
    print("\n5. Comparing PID vs Neural controller...")
    test_states = []
    test_setpoints = []
    test_times = []
    
    system.position = 0.0
    system.velocity = 0.0
    
    for i in range(100):
        time = i * dt
        state = system.get_state(setpoint)
        test_states.append(state)
        test_setpoints.append(setpoint)
        test_times.append(time)
    
    comparison = control_system.compare_controllers(test_states, test_setpoints, test_times)
    print(f"   Comparison results:")
    for controller, metrics in comparison.items():
        if controller != 'winner':
            print(f"      {controller}: mean error = {metrics['mean_error']:.4f}")
    if 'winner' in comparison:
        print(f"   Winner: {comparison['winner']}")
    
    # 6. Monitor stability
    print("\n6. Monitoring stability...")
    state_history = test_states
    stability = control_system.monitor_stability(state_history)
    print(f"   Stability metrics:")
    print(f"      Stable: {stability['stable']}")
    print(f"      Converging: {stability['converging']}")
    print(f"      Oscillating: {stability['oscillating']}")
    print(f"      Max error: {stability['max_error']:.4f}")
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
