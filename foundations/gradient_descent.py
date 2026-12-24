class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        # Objective function: f(x) = x^2
        # Derivative:         f'(x) = 2x
        # Update rule:        x = x - learning_rate * f'(x)
        # Round final answer to 5 decimal places
        def f_prime(x):
            return 2 * x

        x_prev = init
        while iterations:
            iterations -= 1

            x_new = x_prev - learning_rate * f_prime(x_prev)
            x_prev = x_new

        return round(x_prev, 5)
