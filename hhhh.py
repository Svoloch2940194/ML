import numpy as np
import control as ct
import importlib.metadata
import warnings


def get_control_version():
    """Получает версию библиотеки control."""
    try:
        return importlib.metadata.version("control")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


def compute_hinf_norm_manual(A, B, C, omega):
    """
     Ручное вычисление H∞-нормы через формулу G(jw) = C(jwI - A)^{-1}B.
     Это самый надежный способ, не зависящий от версии библиотеки.
     """
    n = A.shape[0]
    max_sv = 0.0
    max_omega = omega[0]

    for w in omega:
        # Строим матрицу (jw*I - A)
        jwI_minus_A = 1j * w * np.eye(n) - A

        try:
            # Вычисляем передаточную функцию на частоте w
            # G(jw) = C * (jwI - A)^{-1} * B
            inv_matrix = np.linalg.inv(jwI_minus_A)
            G_jw = C @ inv_matrix @ B

            # Находим максимальное сингулярное число
            svs = np.linalg.svd(G_jw, compute_uv=False)
            current_max_sv = np.max(svs)

            if current_max_sv > max_sv:
                max_sv = current_max_sv
                max_omega = w
        except np.linalg.LinAlgError:
            # Если матрица вырождена (редко, но бывает на границах)
            continue

    return max_sv, max_omega


def robust_stability_radius(A, B, C, check_real_eigvals=True):
    """
     Вычисляет комплексный радиус робастной устойчивости r = 1/γ.
     Универсальная версия для разных версий библиотеки control.
     """
    A = np.array(A, dtype=float)
    B = np.array(B, dtype=float)
    C = np.array(C, dtype=float)

    # 1. Проверка размерностей
    n = A.shape[0]
    if A.shape[1] != n or B.shape[0] != n or C.shape[1] != n:
        raise ValueError("Несогласованные размерности матриц A, B, C")

    # 2. Проверка собственных чисел
    eigvals = np.linalg.eigvals(A)

    if check_real_eigvals:
        if not np.all(np.isreal(eigvals)):
            raise ValueError("Ошибка: Собственные числа матрицы A содержат комплексные значения.")
        print("OK: Собственные числа матрицы A действительные.")
    else:
        if not np.all(np.isreal(eigvals)):
            warnings.warn("Внимание: собственные числа матрицы A комплексные.")

    # 3. Проверка устойчивости
    if np.any(np.real(eigvals) >= 0):
        raise ValueError("Ошибка: Номинальная система неустойчива (Re(lambda) >= 0).")
    print("OK: Номинальная система устойчива.")

    # 4. Вычисление H∞-нормы
    gamma = None
    method_used = ""

    # Попытка 1: Встроенная функция ct.norm (версии >= 0.9.0)
    try:
        version = get_control_version()
        major, minor = map(int, version.split('.')[:2])
        if major > 0 or minor >= 9:
            gamma = ct.norm(ct.ss(A, B, C, 0), p='inf')
            method_used = f"ct.norm (v{version})"
    except Exception:
        pass

    # Попытка 2: Через freqresp (зависит от версии возврата)
    if gamma is None:
        try:
            sys = ct.ss(A, B, C, 0)
            omega = np.logspace(-4, 4, 5000)
            resp_data = ct.freqresp(sys, omega)

            # Обработка разных форматов возврата
            if isinstance(resp_data, tuple):
                if len(resp_data) == 3:
                    # Старый формат: (omega, mag, phase) - не подходит для SVD напрямую
                    raise ValueError("Старый формат freqresp")
                elif len(resp_data) == 2:
                    _, resp = resp_data
                    # Новый формат: (omega, complex_response)
                    max_sv = 0.0
                    for i in range(len(omega)):
                        G_jw = resp[:, :, i]
                        svs = np.linalg.svd(G_jw, compute_uv=False)
                        max_sv = max(max_sv, np.max(svs))
                    gamma = max_sv
                    method_used = "ct.freqresp (complex)"
        except Exception:
            pass

    # Попытка 3: Ручной расчет (Наиболее надежный)
    if gamma is None:
        print("Используется ручной расчет через формулу пространства состояний...")
        omega = np.logspace(-4, 4, 10000)  # Больше точек для точности
        gamma, peak_omega = compute_hinf_norm_manual(A, B, C, omega)
        method_used = f"Ручной расчет (пик на ω={peak_omega:.2f})"

    if gamma is None or gamma <= 0:
        raise RuntimeError("Не удалось вычислить H∞-норму ни одним из методов.")

    r = 1.0 / gamma

    print("-" * 40)
    print(f"Метод вычисления: {method_used}")
    print(f"H∞-норма (γ)      = {gamma:.6f}")
    print(f"Радиус (r = 1/γ)  = {r:.6f}")
    print("-" * 40)

    return r, gamma


if __name__ == "__main__":
    # Пример системы
    A = np.array([[-1.0, 1.0],
                  [0.0, -1.0]])
    B = np.array([[0.0],
                  [1.0]])
    C = np.array([[1.0, 0.0]])

    print(f"Версия библиотеки control: {get_control_version()}")
    try:
        robust_stability_radius(A, B, C)
    except Exception as e:
        print(f"Критическая ошибка: {e}")
