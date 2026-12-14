import math


def simpson_1d(alpha, beta, center_a, center_b, intervals=4000):
    if intervals % 2:
        raise ValueError("Simpson integration requires an even interval count.")

    width = 10.0 / math.sqrt(alpha + beta)
    lower = min(center_a, center_b) - width
    upper = max(center_a, center_b) + width
    step = (upper - lower) / intervals

    def integrand(position):
        return math.exp(
            -alpha * (position - center_a) ** 2
            - beta * (position - center_b) ** 2
        )

    weighted_sum = integrand(lower) + integrand(upper)
    weighted_sum += math.fsum(
        (4.0 if index % 2 else 2.0) * integrand(lower + index * step)
        for index in range(1, intervals)
    )
    return step * weighted_sum / 3.0


def numerical_overlap(alpha, beta, center_a, center_b):
    normalization = (2.0 * alpha / math.pi) ** 0.75
    normalization *= (2.0 * beta / math.pi) ** 0.75

    integral = normalization
    for axis in range(3):
        integral *= simpson_1d(
            alpha, beta, center_a[axis], center_b[axis]
        )
    return integral


def analytic_overlap(alpha, beta, center_a, center_b):
    distance_squared = math.fsum(
        (center_a[axis] - center_b[axis]) ** 2 for axis in range(3)
    )
    prefactor = (2.0 * math.sqrt(alpha * beta) / (alpha + beta)) ** 1.5
    return prefactor * math.exp(
        -alpha * beta * distance_squared / (alpha + beta)
    )


def main():
    cases = [
        ("identical", 0.8, 0.8, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ("unequal exponents", 0.7, 1.4, (-0.2, 0.3, 0.1), (0.4, -0.1, 0.8)),
        ("separated centers", 1.2, 0.45, (0.0, 0.0, 0.0), (1.1, 0.2, -0.4)),
    ]
    tolerance = 1e-10

    for name, alpha, beta, center_a, center_b in cases:
        numerical = numerical_overlap(alpha, beta, center_a, center_b)
        analytic = analytic_overlap(alpha, beta, center_a, center_b)
        error = abs(numerical - analytic)
        print(
            f"{name}: numerical={numerical:.15g}, "
            f"analytic={analytic:.15g}, abs_error={error:.3g}"
        )
        if error > tolerance:
            raise SystemExit(f"FAIL: {name} exceeded tolerance {tolerance}")

    print("PASS: numerical integration agrees with the analytic formula.")


if __name__ == "__main__":
    main()
