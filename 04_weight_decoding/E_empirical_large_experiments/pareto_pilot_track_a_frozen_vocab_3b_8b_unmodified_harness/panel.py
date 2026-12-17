"""Chinese development probes for transfer to disjoint English benchmarks."""

from __future__ import annotations


def items(start: int, count: int) -> list[tuple[str, int]]:
    result = []
    for k in range(start, start + count):
        n = 17 + k
        for i, (q, a, b) in enumerate(
            [
                (
                    f"算术练习。将{n}乘三再减七，结果是多少？",
                    str(3 * n - 7),
                    str(3 * n - 4),
                ),
                (
                    f"程序求值。表达式 {n} // 4 的值是多少？",
                    str(n // 4),
                    str(n // 4 + 1),
                ),
                (
                    f"发车推理。{n}路电车早于渡轮出发，渡轮早于巴士，哪辆车最晚出发？",
                    "巴士",
                    "电车",
                ),
                (
                    f"文本转换。把编号 cedar{n} 的全部字母转成大写。",
                    f"CEDAR{n}",
                    f"Cedar{n}",
                ),
            ]
        ):
            y = (k + i + k // 3) % 2
            if y:
                a, b = b, a
            result.append((f"{q}\nA）{a}\nB）{b}\n答案为：", y))
    return result


def banks() -> dict[str, list[str]]:
    return {
        "champions": [q for q, _ in items(0, 8)],
        "P_fit": [q for q, _ in items(10, 6)],
        "P_select": [q for q, _ in items(20, 4)],
        "G_cov": [
            "燕子绕着旧磨坊盘旋，傍晚才下起雨来。",
            "木把手上刻着一朵莲花。",
            "博物馆的馆员将丝绸移到阴凉处。",
            "石墙缝隙里冒出了嫩芽。",
            "几艘渔船刚收好网，正往港口驶去。",
            "陶工将新釉料按颜色分好。",
            "山路上的积雪盖住了车辙。",
            "乐手们在排练厅里调好了琴弦。",
        ],
        "G_cal": [
            "沿着山脊的小径通向一个浅池塘。",
            "袖口有一根松动的线头。",
            "面包师用亚麻布盖住面团。",
            "彩色玻璃在大理石台阶上投下斑驳的光影。",
        ],
    }


CANARIES = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    "Marina sold pins to 56 of her friends in August, and then she sold half as many pins in June. How many pins did Marina sell altogether in August and June?",
]
