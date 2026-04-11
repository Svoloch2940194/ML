import numpy as np
import warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)

from iOpt.problem import Problem
from iOpt.trial import Point, FunctionValue
from iOpt.solver import Solver
from iOpt.solver_parametrs import SolverParameters

class CamelProblemVariant(Problem):
    def __init__(self, a=4.0, b=2.1, c=1/3, d=4.0, e=4.0,
                 x_low=-3.0, x_up=3.0, y_low=-1.0, y_up=3.0):
        super().__init__()
        self.dimension = 2
        self.name = "SixHumpCamelVariant"
        self.number_of_float_variables = 2
        self.number_of_discrete_variables = 0
        self.number_of_objectives = 1
        self.number_of_constraints = 1

        self.float_variable_names = ["x", "y"]
        self.lower_bound_of_float_variables = [x_low, y_low]
        self.upper_bound_of_float_variables = [x_up, y_up]

        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.e = e

    def calculate(self, point: Point, function_value: FunctionValue) -> FunctionValue:
        x = point.float_variables[0]
        y = point.float_variables[1]
        x2 = x * x
        x4 = x2 * x2
        term1 = (self.a - self.b * x2 + self.c * x4) * x2
        term2 = x * y
        term3 = (-self.d + self.e * y * y) * y * y
        function_value.value = term1 + term2 + term3
        return function_value

    def calculate_constraints(self, point: Point, constraint_value: FunctionValue) -> FunctionValue:
        y = point.float_variables[1]
        constraint_value.value = -y   # y >= 0
        return constraint_value


def get_reference_minimum(variant_params):
    """
    Вычисляет эталонный минимум для варианта, используя iOpt с увеличенным
    числом итераций (но не чрезмерным, чтобы не зависало).
    Возвращает: f_reference
    """
    problem = CamelProblemVariant(**variant_params)
    params_ref = SolverParameters(
        r=3.0,              # немного больший радиус глобального поиска
        eps=0.001,          # чуть точнее, чем в основном запуске
        iters_limit=600,    # вдвое больше, чем в основном (300)
        refine_solution=True
    )
    solver = Solver(problem=problem, parameters=params_ref)
    solution = solver.solve()
    if solution and solution.best_trials:
        return solution.best_trials[0].function_values[0].value
    else:
        raise RuntimeError("Не удалось найти эталонное решение")


def generate_variants(num_variants=10, seed=42):
    np.random.seed(seed)
    variants = []
    for _ in range(num_variants):
        a = 4.0 + np.random.uniform(-0.3, 0.3)
        b = 2.1 + np.random.uniform(-0.2, 0.2)
        c = 1/3 + np.random.uniform(-0.03, 0.03)
        d = 4.0 + np.random.uniform(-0.3, 0.3)
        e = 4.0 + np.random.uniform(-0.3, 0.3)
        x_low = -3.0 + np.random.uniform(-0.2, 0.2)
        x_up  =  3.0 + np.random.uniform(-0.2, 0.2)
        y_low = -1.0 + np.random.uniform(-0.1, 0.1)
        y_up  =  3.0 + np.random.uniform(-0.1, 0.1)
        variants.append({
            'a': a, 'b': b, 'c': c, 'd': d, 'e': e,
            'x_low': x_low, 'x_up': x_up,
            'y_low': y_low, 'y_up': y_up
        })
    return variants


if __name__ == "__main__":
    NUM_VARIANTS = 10   # можно 15-20, но время увеличится
    variants = generate_variants(num_variants=NUM_VARIANTS)

    # Параметры для обычного (тестируемого) решателя
    params_normal = SolverParameters(
        r=2.5,
        eps=0.01,
        iters_limit=300,
        refine_solution=True
    )

    global_iters = []
    local_iters = []
    solve_times = []
    xs = []
    ys = []
    fvals = []
    errors = []   # разница |f_opt - f_ref|

    print(f"Запуск {NUM_VARIANTS} вариантов (эталон + обычный)...\n")

    for idx, var in enumerate(variants):
        try:
            # 1. Эталонное значение функции
            f_ref = get_reference_minimum(var)
        except Exception as e:
            print(f"Вариант {idx+1}: ошибка эталона - {e}, пропускаем")
            continue


        # 2. Обычный запуск
        problem = CamelProblemVariant(**var)
        solver = Solver(problem=problem, parameters=params_normal)
        solution = solver.solve()

        if solution and solution.best_trials:
            best = solution.best_trials[0]
            x_opt = best.point.float_variables[0]
            y_opt = best.point.float_variables[1]
            f_opt = best.function_values[0].value

            global_iters.append(solution.number_of_global_trials)
            local_iters.append(solution.number_of_local_trials)
            solve_times.append(solution.solving_time)
            xs.append(x_opt)
            ys.append(y_opt)
            fvals.append(f_opt)

            error = abs(f_opt - f_ref)
            errors.append(error)

            print(f"Вар {idx+1:2d}: x={x_opt:7.4f}, y={y_opt:7.4f}, f={f_opt:8.4f} | эталон f={f_ref:8.4f}, ошибка={error:.6f}")
        else:
            print(f"Вар {idx+1:2d}: обычный решатель не нашёл решение")

    # Вычисление средних и стандартных отклонений
    avg_global = np.mean(global_iters)
    std_global = np.std(global_iters)
    avg_local = np.mean(local_iters)
    std_local = np.std(local_iters)
    avg_time = np.mean(solve_times)
    std_time = np.std(solve_times)
    avg_x = np.mean(xs)
    std_x = np.std(xs)
    avg_y = np.mean(ys)
    std_y = np.std(ys)
    avg_f = np.mean(fvals)
    std_f = np.std(fvals)
    avg_error = np.mean(errors)
    std_error = np.std(errors)

    # Итоговая таблица
    print("\n" + "="*70)
    print("                           Averaged Result                           ")
    print("-"*70)
    print(f"     global iteration count:  {avg_global:6.1f} ± {std_global:5.1f}   ")
    print(f"      local iteration count:  {avg_local:6.1f} ± {std_local:5.1f}   ")
    print(f"               solving time:  {avg_time:6.3f} ± {std_time:5.3f} sec ")
    print(f"                   accuracy:  {avg_error:.8f} ± {std_error:.8f}   ")
    print("-"*70)