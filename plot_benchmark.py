import csv
import math
import sys
from html import escape
from pathlib import Path


WIDTH = 1000
HEIGHT = 640
LEFT = 100
RIGHT = 35
TOP = 105
BOTTOM = 85


def format_tick(value):
    if value >= 1000:
        return f"{value / 1000:.0f}k"
    return f"{value:g}"


def create_chart(csv_path, svg_path):
    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No benchmark rows found in {csv_path}")

    batch_sizes = [int(row["batch_size"]) for row in rows]
    series = [
        ("CPU baseline", "cpu_median_ms", "#2166ac"),
        ("GPU kernel only", "gpu_kernel_median_ms", "#b2182b"),
        ("GPU including transfers", "gpu_with_transfers_median_ms", "#1b7837"),
    ]
    for row in rows:
        for _, column, _ in series:
            if float(row[column]) <= 0.0:
                raise ValueError(f"{column} must contain positive timings for log scale")

    plot_width = WIDTH - LEFT - RIGHT
    plot_height = HEIGHT - TOP - BOTTOM
    x_min = math.log10(min(batch_sizes))
    x_max = math.log10(max(batch_sizes))
    timings_us = [
        float(row[column]) * 1000.0
        for row in rows
        for _, column, _ in series
    ]
    y_min = math.log10(min(timings_us))
    y_max = math.log10(max(timings_us))
    y_padding = (y_max - y_min) * 0.08
    y_min -= y_padding
    y_max += y_padding

    def x_position(batch_size):
        return LEFT + (math.log10(batch_size) - x_min) / (x_max - x_min) * plot_width

    def y_position(microseconds):
        return TOP + (y_max - math.log10(microseconds)) / (y_max - y_min) * plot_height

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}">',
        "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>",
        '<text x="500" y="34" text-anchor="middle" font-family="Arial" '
        'font-size="22" font-weight="bold">Gaussian overlap runtime by batch size</text>',
        f'<text x="500" y="62" text-anchor="middle" font-family="Arial" '
        f'font-size="13">Median of {escape(rows[0]["repetitions"])} runs after '
        f'{escape(rows[0]["warmup_runs"])} warm-ups; '
        f'{escape(rows[0]["gpu_name"])}, double precision</text>',
    ]

    x_ticks = [1, 10, 100, 1000, 10000, 100000, 262144]
    for tick in x_ticks:
        if min(batch_sizes) <= tick <= max(batch_sizes):
            x = x_position(tick)
            parts.extend([
                f'<line x1="{x:.2f}" y1="{TOP}" x2="{x:.2f}" '
                f'y2="{HEIGHT - BOTTOM}" stroke="#dddddd"/>',
                f'<text x="{x:.2f}" y="{HEIGHT - BOTTOM + 24}" text-anchor="middle" '
                f'font-family="Arial" font-size="12">{escape(format_tick(tick))}</text>',
            ])

    first_y_tick = math.floor(y_min)
    last_y_tick = math.ceil(y_max)
    for exponent in range(first_y_tick, last_y_tick + 1):
        tick = 10.0 ** exponent
        y = y_position(tick)
        if TOP <= y <= HEIGHT - BOTTOM:
            parts.extend([
                f'<line x1="{LEFT}" y1="{y:.2f}" x2="{WIDTH - RIGHT}" '
                f'y2="{y:.2f}" stroke="#dddddd"/>',
                f'<text x="{LEFT - 12}" y="{y + 4:.2f}" text-anchor="end" '
                f'font-family="Arial" font-size="12">{escape(format_tick(tick))}</text>',
            ])

    parts.extend([
        f'<line x1="{LEFT}" y1="{TOP}" x2="{LEFT}" y2="{HEIGHT - BOTTOM}" '
        'stroke="#333333"/>',
        f'<line x1="{LEFT}" y1="{HEIGHT - BOTTOM}" x2="{WIDTH - RIGHT}" '
        f'y2="{HEIGHT - BOTTOM}" stroke="#333333"/>',
        f'<text x="{LEFT + plot_width / 2:.2f}" y="{HEIGHT - 26}" text-anchor="middle" '
        'font-family="Arial" font-size="14">Batch size (pairs, log scale)</text>',
        f'<text x="25" y="{TOP + plot_height / 2:.2f}" text-anchor="middle" '
        'font-family="Arial" font-size="14" '
        f'transform="rotate(-90 25 {TOP + plot_height / 2:.2f})">'
        'Median runtime (microseconds, log scale)</text>',
    ])

    legend_x = LEFT
    for name, column, color in series:
        points = [
            (x_position(int(row["batch_size"])),
             y_position(float(row[column]) * 1000.0))
            for row in rows
        ]
        point_text = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        parts.append(
            f'<polyline points="{point_text}" fill="none" stroke="{color}" '
            'stroke-width="2.5"/>'
        )
        for x, y in points:
            parts.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"/>'
            )
        parts.extend([
            f'<line x1="{legend_x}" y1="83" x2="{legend_x + 28}" y2="83" '
            f'stroke="{color}" stroke-width="3"/>',
            f'<text x="{legend_x + 35}" y="87" font-family="Arial" '
            f'font-size="13">{escape(name)}</text>',
        ])
        legend_x += 260

    parts.append("</svg>")
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Chart saved to {svg_path}")


def main():
    project_dir = Path(__file__).resolve().parent
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else project_dir / "benchmark_results.csv"
    svg_path = Path(sys.argv[2]) if len(sys.argv) > 2 else project_dir / "benchmark_chart.svg"
    create_chart(csv_path, svg_path)


if __name__ == "__main__":
    main()
