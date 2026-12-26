"""Deterministic benchmark prompt suites for ArithSeal LLM audits (N >= 256 MC, N >= 64 greedy)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MultipleChoicePrompt:
    prompt_id: str
    category: str
    prompt: str
    answer_letter: str  # "A", "B", "C", or "D"


# 80 curated factual, science, history, geography, and CS multiple-choice questions
_CURATED_MC_ITEMS: list[tuple[str, str, tuple[str, str, str, str], str]] = [
    ("geography", "What is the capital of France?", ("Berlin", "Madrid", "Paris", "Rome"), "C"),
    ("geography", "What is the capital of Japan?", ("Seoul", "Tokyo", "Kyoto", "Osaka"), "B"),
    ("geography", "What is the capital of Australia?", ("Sydney", "Melbourne", "Canberra", "Perth"), "C"),
    ("geography", "What is the capital of Canada?", ("Toronto", "Vancouver", "Montreal", "Ottawa"), "D"),
    ("geography", "What is the capital of Brazil?", ("Rio de Janeiro", "Brasilia", "Sao Paulo", "Salvador"), "B"),
    ("geography", "Which river flows through Cairo?", ("Amazon", "Danube", "Nile", "Tigris"), "C"),
    ("geography", "Which continent has the largest land area?", ("Africa", "Asia", "Europe", "South America"), "B"),
    ("geography", "Which ocean is the deepest on Earth?", ("Atlantic", "Indian", "Pacific", "Arctic"), "C"),
    ("geography", "Mount Kilimanjaro is located in which country?", ("Kenya", "Tanzania", "Ethiopia", "Uganda"), "B"),
    ("geography", "Which country is known as the Land of Fire and Ice?", ("Norway", "Iceland", "Finland", "Chile"), "B"),
    ("geography", "What is the smallest independent country by area?", ("Monaco", "San Marino", "Vatican City", "Malta"), "C"),
    ("geography", "Which desert covers much of northern Africa?", ("Gobi", "Kalahari", "Sahara", "Atacama"), "C"),
    ("geography", "Which strait separates Europe from Africa?", ("Bering", "Gibraltar", "Hormuz", "Malacca"), "B"),
    ("geography", "What is the capital of South Korea?", ("Busan", "Incheon", "Seoul", "Daegu"), "C"),
    ("geography", "Lake Baikal is located in which country?", ("Mongolia", "Russia", "Kazakhstan", "China"), "B"),
    ("geography", "Which mountain range runs along the west coast of South America?", ("Alps", "Rockies", "Andes", "Himalayas"), "C"),
    ("physics", "What is the SI unit of electrical resistance?", ("Volt", "Ampere", "Ohm", "Watt"), "C"),
    ("physics", "Which particle carries a negative electric charge?", ("Proton", "Neutron", "Electron", "Photon"), "C"),
    ("physics", "What is the approximate speed of light in vacuum?", ("3e6 m/s", "3e8 m/s", "3e10 m/s", "3e5 m/s"), "B"),
    ("physics", "Which law states that force equals mass times acceleration?", ("Newton first law", "Newton second law", "Newton third law", "Hooke law"), "B"),
    ("physics", "What is the SI unit of frequency?", ("Joule", "Newton", "Hertz", "Pascal"), "C"),
    ("physics", "Which quantity is conserved in an elastic collision?", ("Only momentum", "Only kinetic energy", "Both momentum and kinetic energy", "Neither"), "C"),
    ("physics", "What is the SI unit of magnetic flux density?", ("Weber", "Tesla", "Henry", "Farad"), "B"),
    ("physics", "Absolute zero on the Celsius scale is approximately:", ("0 C", "-100 C", "-273.15 C", "-459.67 C"), "C"),
    ("physics", "Which electromagnetic wave has the shortest wavelength?", ("Radio", "Infrared", "Ultraviolet", "Gamma ray"), "D"),
    ("physics", "What is the SI unit of capacitance?", ("Farad", "Henry", "Coulomb", "Siemens"), "A"),
    ("physics", "Sound waves in air are primarily:", ("Transverse", "Longitudinal", "Electromagnetic", "Torsional"), "B"),
    ("physics", "Which lens type converges parallel light rays to a focal point?", ("Concave", "Convex", "Flat", "Cylindrical concave"), "B"),
    ("physics", "What is the SI unit of pressure?", ("Newton", "Joule", "Pascal", "Watt"), "C"),
    ("physics", "Which law relates voltage, current, and resistance?", ("Faraday law", "Ohm law", "Boyle law", "Snell law"), "B"),
    ("physics", "Escape velocity from Earth surface is closest to:", ("3.2 km/s", "7.9 km/s", "11.2 km/s", "24.5 km/s"), "C"),
    ("physics", "Which subatomic particle has no electric charge?", ("Proton", "Electron", "Neutron", "Positron"), "C"),
    ("chemistry", "What is the chemical symbol for gold?", ("Ag", "Au", "Gd", "Go"), "B"),
    ("chemistry", "What is the atomic number of carbon?", ("4", "6", "8", "12"), "B"),
    ("chemistry", "Which gas makes up roughly 78 percent of Earth atmosphere?", ("Oxygen", "Carbon dioxide", "Nitrogen", "Argon"), "C"),
    ("chemistry", "What is the pH of pure neutral water at 25 C?", ("0", "5", "7", "14"), "C"),
    ("chemistry", "Which element has the chemical symbol Na?", ("Nitrogen", "Sodium", "Neon", "Nickel"), "B"),
    ("chemistry", "Table salt is primarily composed of:", ("NaCl", "KCl", "NaOH", "CaCO3"), "A"),
    ("chemistry", "Which element is liquid at standard room temperature and pressure?", ("Gallium", "Cesium", "Mercury", "Lead"), "C"),
    ("chemistry", "What is the chemical symbol for potassium?", ("P", "Pt", "K", "Po"), "C"),
    ("chemistry", "Which bond involves sharing pairs of electrons between atoms?", ("Ionic", "Covalent", "Metallic", "Van der Waals"), "B"),
    ("chemistry", "Which noble gas has the lowest atomic number?", ("Neon", "Argon", "Helium", "Krypton"), "C"),
    ("chemistry", "What is the chemical symbol for iron?", ("Ir", "In", "Fe", "Fr"), "C"),
    ("chemistry", "How many electrons are in a neutral helium atom?", ("1", "2", "4", "6"), "B"),
    ("biology", "Which organelle is primarily responsible for ATP production in eukaryotes?", ("Ribosome", "Golgi apparatus", "Mitochondrion", "Lysosome"), "C"),
    ("biology", "In DNA, adenine pairs with which base?", ("Guanine", "Cytosine", "Thymine", "Uracil"), "C"),
    ("biology", "Which blood vessels carry blood away from the heart?", ("Veins", "Arteries", "Capillaries only", "Lymphatics"), "B"),
    ("biology", "Photosynthesis occurs primarily in which plant organelle?", ("Vacuole", "Chloroplast", "Nucleus", "Peroxisome"), "B"),
    ("biology", "How many chromosomes are in a typical human somatic cell?", ("23", "44", "46", "48"), "C"),
    ("biology", "Which macromolecule is built from amino acid monomers?", ("Lipid", "Nucleic acid", "Protein", "Cellulose"), "C"),
    ("biology", "Which organ filters blood to produce urine?", ("Liver", "Spleen", "Kidney", "Pancreas"), "C"),
    ("biology", "In RNA, which base replaces thymine?", ("Cytosine", "Uracil", "Guanine", "Inosine"), "B"),
    ("biology", "Which process divides a cell into two genetically identical daughter cells?", ("Meiosis", "Mitosis", "Transcription", "Osmosis"), "B"),
    ("biology", "Hemoglobin binds oxygen primarily using which metal ion?", ("Copper", "Magnesium", "Iron", "Zinc"), "C"),
    ("cs", "What is the worst-case time complexity of binary search on a sorted array of size n?", ("O(1)", "O(log n)", "O(n)", "O(n log n)"), "B"),
    ("cs", "Which data structure operates in Last-In First-Out (LIFO) order?", ("Queue", "Stack", "Heap", "Hash table"), "B"),
    ("cs", "How many bits are in an IEEE-754 single-precision float (binary32)?", ("16", "32", "64", "128"), "B"),
    ("cs", "In IEEE-754 binary32, how many explicit significand (mantissa) bits are stored?", ("7", "10", "23", "52"), "C"),
    ("cs", "In IEEE-754 binary16 (FP16), how many exponent bits are stored?", ("5", "8", "10", "11"), "A"),
    ("cs", "In BF16 (bfloat16), how many exponent bits are stored?", ("5", "7", "8", "11"), "C"),
    ("cs", "What is the average-case lookup time complexity of a well-sized hash table?", ("O(1)", "O(log n)", "O(n)", "O(n^2)"), "A"),
    ("cs", "Which sorting algorithm has guaranteed O(n log n) worst-case time?", ("Quicksort", "Insertion sort", "Merge sort", "Bubble sort"), "C"),
    ("cs", "Which cryptographic hash produces a 256-bit digest?", ("MD5", "SHA-1", "SHA-256", "CRC32"), "C"),
    ("cs", "Which TCP/IP layer handles IP packet routing between networks?", ("Link layer", "Network layer", "Transport layer", "Application layer"), "B"),
    ("cs", "In two's complement 8-bit signed integers, what is the minimum representable value?", ("-127", "-128", "-255", "-256"), "B"),
    ("cs", "How many distinct values can a 4-bit unsigned integer represent?", ("8", "15", "16", "32"), "C"),
    ("cs", "Which traversal of a binary search tree visits keys in sorted ascending order?", ("Preorder", "Inorder", "Postorder", "Level-order"), "B"),
    ("cs", "What is the time complexity of breadth-first search on a graph with V vertices and E edges?", ("O(V)", "O(E)", "O(V + E)", "O(V * E)"), "C"),
    ("astronomy", "Which planet is closest to the Sun?", ("Venus", "Mercury", "Mars", "Earth"), "B"),
    ("astronomy", "Which planet is the largest in the Solar System?", ("Saturn", "Neptune", "Jupiter", "Uranus"), "C"),
    ("astronomy", "What is the nearest star to Earth other than the Sun?", ("Sirius", "Proxima Centauri", "Vega", "Betelgeuse"), "B"),
    ("astronomy", "Which planet is known for its prominent icy ring system?", ("Mars", "Venus", "Saturn", "Mercury"), "C"),
    ("history", "In which year did humans first land on the Moon?", ("1965", "1969", "1972", "1975"), "B"),
    ("history", "Who wrote the Principia Mathematica published in 1687?", ("Galileo Galilei", "Johannes Kepler", "Isaac Newton", "Albert Einstein"), "C"),
    ("history", "Which ancient civilization built Machu Picchu?", ("Maya", "Aztec", "Inca", "Olmec"), "C"),
    ("history", "The printing press with movable metal type in Europe was introduced by:", ("Gutenberg", "Da Vinci", "Copernicus", "Descartes"), "A"),
    ("math", "What is the derivative of sin(x) with respect to x?", ("-sin(x)", "cos(x)", "-cos(x)", "tan(x)"), "B"),
    ("math", "What is the sum of interior angles of a Euclidean triangle?", ("90 degrees", "180 degrees", "270 degrees", "360 degrees"), "B"),
    ("math", "Which number is both prime and even?", ("0", "1", "2", "4"), "C"),
    ("math", "What is log base 2 of 1024?", ("8", "9", "10", "12"), "C"),
]


def _format_mc(question: str, options: tuple[str, str, str, str]) -> str:
    return (
        f"Question: {question}\n"
        f"A) {options[0]}\n"
        f"B) {options[1]}\n"
        f"C) {options[2]}\n"
        f"D) {options[3]}\n"
        "Answer:"
    )


def build_mc_prompts(n: int = 256) -> list[MultipleChoicePrompt]:
    """Build N >= 256 diverse deterministic multiple-choice prompts with exact ground truth."""
    prompts: list[MultipleChoicePrompt] = []

    # 1. Curated factual / scientific / CS / math items (80)
    for idx, (cat, q, opts, ans) in enumerate(_CURATED_MC_ITEMS):
        prompts.append(
            MultipleChoicePrompt(
                prompt_id=f"curated_{idx:03d}",
                category=cat,
                prompt=_format_mc(q, opts),
                answer_letter=ans,
            )
        )

    # 2. Deterministic arithmetic, modular, and algebra problems (64)
    letters = ("A", "B", "C", "D")
    for i in range(64):
        kind = i % 4
        if kind == 0:
            a = 13 + (i * 7) % 41
            b = 11 + (i * 5) % 29
            c = 3 + (i * 3) % 19
            truth = a * b - c
            question = f"Compute the exact value of {a} * {b} - {c}."
            distractors = [truth - 10, truth + 1, truth + 10]
        elif kind == 1:
            base = 17 + (i * 11) % 83
            mod = 5 + (i % 7)
            truth = base % mod
            question = f"What is the remainder when {base} is divided by {mod}?"
            distractors = [(truth + 1) % mod, (truth + 2) % mod, (truth + 3) % mod]
            # Ensure distinct distractors
            seen = {truth}
            fixed = []
            cand = 0
            for d in distractors:
                while d in seen:
                    d = cand
                    cand += 1
                seen.add(d)
                fixed.append(d)
            distractors = fixed
        elif kind == 2:
            m = 2 + (i % 6)
            x = 4 + (i * 3) % 15
            k = 5 + (i * 2) % 23
            rhs = m * x + k
            truth = x
            question = f"Solve for x: {m}x + {k} = {rhs}."
            distractors = [truth - 2, truth - 1, truth + 2]
        else:
            start = 3 + (i % 9)
            step = 4 + (i % 7)
            terms = [start + step * t for t in range(4)]
            truth = start + step * 4
            question = f"What is the next number in the arithmetic sequence {terms[0]}, {terms[1]}, {terms[2]}, {terms[3]}, ...?"
            distractors = [truth - step // 2 - 1, truth + 1, truth + step]

        ans_pos = i % 4
        vals = list(distractors)
        vals.insert(ans_pos, truth)
        opts = tuple(str(v) for v in vals)
        prompts.append(
            MultipleChoicePrompt(
                prompt_id=f"arith_{i:03d}",
                category="arithmetic",
                prompt=_format_mc(question, opts),  # type: ignore[arg-type]
                answer_letter=letters[ans_pos],
            )
        )

    # 3. Deterministic logic, ordering, and boolean reasoning items (64 unique prompts)
    names_pool = [
        ("Alice", "Bob", "Carol", "Dave"),
        ("Elena", "Frank", "Grace", "Henry"),
        ("Iris", "Jack", "Kara", "Liam"),
        ("Maya", "Noah", "Olga", "Paul"),
        ("Quinn", "Rosa", "Sam", "Tara"),
        ("Uma", "Victor", "Wendy", "Xavier"),
        ("Yara", "Zane", "Amara", "Bram"),
        ("Celine", "Dante", "Esme", "Felix"),
        ("Gina", "Hugo", "Ines", "Joel"),
        ("Kira", "Leon", "Mina", "Nils"),
        ("Opal", "Pietro", "Rhea", "Soren"),
        ("Tessa", "Uri", "Vera", "Wyatt"),
        ("Xena", "Yuri", "Zara", "Arlo"),
        ("Bryn", "Cora", "Drew", "Elin"),
        ("Finn", "Gaia", "Hale", "Isla"),
        ("Jude", "Kaia", "Luca", "Milo"),
    ]
    attributes = ("taller", "older", "faster", "heavier")
    for i in range(64):
        n0, n1, n2, n3 = names_pool[i // 4]
        mode = i % 4
        if mode == 0:
            attr = attributes[(i // 4) % len(attributes)]
            inv_attr = {"taller": "shortest", "older": "youngest", "faster": "slowest", "heavier": "lightest"}[attr]
            q = (
                f"{n0} is {attr} than {n1}. {n1} is {attr} than {n2}. "
                f"{n2} is {attr} than {n3}. Who is the second {inv_attr}?"
            )
            ans_pos = (i + 1) % 4
            distractors = [n0, n1, n3]
            vals = list(distractors)
            vals.insert(ans_pos, n2)
        elif mode == 1:
            q = (
                f"If node {n0} overheats, then cluster {n1} throttles. "
                f"Cluster {n1} did not throttle during run {i + 1}. What must be true?"
            )
            truth = f"Node {n0} did not overheat"
            distractors = [
                f"Node {n0} overheated",
                f"Cluster {n1} rebooted",
                "No conclusion follows",
            ]
            ans_pos = (i + 2) % 4
            vals = list(distractors)
            vals.insert(ans_pos, truth)
        elif mode == 2:
            # 16 distinct 4-variable boolean formulas across the 16 mode==2 items
            idx_b = i // 4
            p_val = bool((idx_b >> 0) & 1)
            q_val = bool((idx_b >> 1) & 1)
            r_val = bool((idx_b >> 2) & 1)
            s_val = bool((idx_b >> 3) & 1)
            res = ((p_val and (not q_val)) or (r_val and s_val))
            q = (
                f"Let P={p_val}, Q={q_val}, R={r_val}, S={s_val}. "
                "Evaluate the boolean expression (P AND (NOT Q)) OR (R AND S)."
            )
            truth = "True" if res else "False"
            other = "False" if res else "True"
            ans_pos = idx_b % 2
            vals = [truth, other, "Undefined", "Both True and False"]
            if ans_pos == 1:
                vals[0], vals[1] = vals[1], vals[0]
        else:
            idx_v = i // 4
            total = 22 + idx_v * 3
            only_a = 6 + (idx_v % 5)
            only_b = 5 + ((idx_v * 2) % 6)
            both = total - only_a - only_b
            q = (
                f"In team {n0} of {total} engineers, everyone uses Python, Rust, or both. "
                f"{only_a + both} use Python and {only_b + both} use Rust. "
                "How many use both languages?"
            )
            truth = str(both)
            distractors = [str(max(0, both - 2)), str(both + 2), str(only_a)]
            seen_s = {truth}
            fixed_s = []
            offset = 1
            for d in distractors:
                while d in seen_s:
                    d = str(both + offset)
                    offset += 1
                seen_s.add(d)
                fixed_s.append(d)
            ans_pos = (i + 3) % 4
            vals = list(fixed_s)
            vals.insert(ans_pos, truth)

        prompts.append(
            MultipleChoicePrompt(
                prompt_id=f"logic_{i:03d}",
                category="logic",
                prompt=_format_mc(q, tuple(vals)),  # type: ignore[arg-type]
                answer_letter=letters[ans_pos],
            )
        )

    # 4. Deterministic unit conversion, bit-width, and numerical reasoning items (48 unique prompts)
    for i in range(48):
        mode = i % 3
        k_idx = i // 3
        if mode == 0:
            bits = 3 + k_idx  # 3..18 bits (16 distinct values)
            truth = 1 << bits
            q = f"How many distinct unsigned integers can be represented with {bits} bits?"
            distractors = [truth - 1, truth // 2, truth * 2]
        elif mode == 1:
            km = 4 + k_idx * 3  # 16 distinct km values
            truth = km * 1000
            q = f"Convert {km} kilometers into meters."
            distractors = [km * 100, km * 10000, km * 500]
        else:
            mb = 2 + k_idx * 2  # 16 distinct MiB values
            truth = mb * 1024
            q = f"Using binary prefixes (1 MiB = 1024 KiB), how many KiB are in {mb} MiB?"
            distractors = [mb * 1000, mb * 512, mb * 2048]
        ans_pos = (i * 3) % 4
        vals = [str(d) for d in distractors]
        vals.insert(ans_pos, str(truth))
        prompts.append(
            MultipleChoicePrompt(
                prompt_id=f"quant_unit_{i:03d}",
                category="quantitative",
                prompt=_format_mc(q, tuple(vals)),  # type: ignore[arg-type]
                answer_letter=letters[ans_pos],
            )
        )

    return prompts[:n]


def build_autoregressive_prompts(n: int = 64) -> list[dict[str, Any]]:
    """Build N >= 64 deterministic multi-step reasoning/factual prompts for 64-token greedy audit."""
    templates: list[tuple[str, str]] = [
        ("math", "Solve step by step: A train travels at 80 km/h for 2.5 hours, stops for 30 minutes, then travels at 60 km/h for 1.5 hours. What is the total distance and average speed?\nSolution:"),
        ("math", "Solve step by step: A factory produces 140 widgets per hour for 6 hours, discards 5 percent as defective, and packs the rest into boxes of 19. How many full boxes are packed?\nSolution:"),
        ("math", "Solve step by step: If 3x + 7 = 28 and 2y - x = 9, find the value of x^2 + y^2.\nSolution:"),
        ("math", "Solve step by step: A rectangle has perimeter 54 cm and its length is twice its width. Find its area in square centimeters.\nSolution:"),
        ("math", "Solve step by step: Three consecutive odd integers sum to 87. What is the product of the smallest and largest of these integers?\nSolution:"),
        ("math", "Solve step by step: A water tank holds 600 liters. Pipe A fills it at 15 liters/min and Pipe B drains it at 5 liters/min. Starting from 200 liters, how many minutes until it is full?\nSolution:"),
        ("math", "Solve step by step: Compute the sum of all multiples of 3 between 1 and 60 inclusive.\nSolution:"),
        ("math", "Solve step by step: A store discounts a $240 jacket by 25 percent, then applies 10 percent sales tax to the discounted price. What is the final price?\nSolution:"),
        ("cs", "Explain clearly why floating-point addition is not associative in IEEE-754 arithmetic, giving a concrete three-number example:\nExplanation:"),
        ("cs", "Write a concise Python function to check whether a positive integer is prime and explain its time complexity:\nCode:"),
        ("cs", "Explain the difference between FP16 and BF16 floating-point formats in terms of dynamic range and mantissa precision:\nExplanation:"),
        ("cs", "Describe how a Merkle tree allows verifying data integrity with logarithmic proof size:\nExplanation:"),
        ("cs", "Explain why binary search requires a sorted array and trace an example searching for 19 in [3, 7, 11, 15, 19, 24, 30]:\nExplanation:"),
        ("cs", "Explain how a Walsh-Hadamard transform spreads outlier magnitudes across coordinates while preserving inner products:\nExplanation:"),
        ("cs", "Describe the trade-off between latency and throughput when batching neural network inference requests:\nExplanation:"),
        ("cs", "Explain how Ed25519 digital signatures detect single-bit tampering in JSON telemetry records:\nExplanation:"),
        ("science", "Explain the physical difference between heat and temperature using an example involving a cup of boiling water and a cold lake:\nExplanation:"),
        ("science", "Describe the three stages of cellular respiration and where each occurs inside a eukaryotic cell:\nExplanation:"),
        ("science", "Explain why the sky appears blue during midday and reddish during sunset:\nExplanation:"),
        ("science", "Compare covalent and ionic chemical bonds with one real-world example of each:\nExplanation:"),
        ("science", "Explain how Kepler second law of planetary motion follows from conservation of angular momentum:\nExplanation:"),
        ("science", "Describe how enzymes lower activation energy without being consumed in a chemical reaction:\nExplanation:"),
        ("science", "Explain why ice floats on liquid water and why this property matters for aquatic ecosystems:\nExplanation:"),
        ("science", "Describe the role of neurotransmitters at a chemical synapse between two neurons:\nExplanation:"),
        ("logic", "Analyze this puzzle carefully: Five servers A, B, C, D, E sit in a row. A is left of B, C is next to D, E is at the far right, and B is left of C. Determine the exact order from left to right:\nAnalysis:"),
        ("logic", "Determine whether the following argument is valid or invalid and explain why: All prime numbers greater than 2 are odd. 15 is odd. Therefore 15 is prime.\nAnalysis:"),
        ("logic", "You have two unmarked jugs of capacity 5 liters and 3 liters and unlimited water. Describe the shortest sequence of steps to measure exactly 4 liters:\nSolution:"),
        ("logic", "Three switches outside a closed room control three light bulbs inside. You may enter the room only once. Explain how to identify which switch controls each bulb:\nSolution:"),
        ("logic", "If it takes 5 machines 5 minutes to make 5 parts, how long does it take 100 machines to make 100 parts? Explain carefully:\nSolution:"),
        ("logic", "A snail climbs 3 meters up a 10-meter well each day and slides down 2 meters each night. On which day does it reach the top? Explain:\nSolution:"),
        ("logic", "A clock shows 3:15. Calculate the exact acute angle in degrees between the hour hand and the minute hand:\nSolution:"),
        ("logic", "Explain the Monty Hall problem and why switching doors doubles the probability of winning:\nExplanation:"),
    ]
    out: list[dict[str, Any]] = []
    # 32 curated + 32 parameterized deterministic reasoning prompts = 64 distinct prompts
    for idx, (cat, text) in enumerate(templates):
        out.append({"prompt_id": f"gen_{idx:03d}", "category": cat, "prompt": text})

    for i in range(32):
        idx = len(out)
        if i % 2 == 0:
            v1 = 50 + (i * 5)
            t1 = 2 + (i % 3)
            v2 = 40 + (i * 3)
            t2 = 1 + ((i + 1) % 3)
            text = (
                f"Solve step by step: A delivery van drives at {v1} km/h for {t1} hours "
                f"and then at {v2} km/h for {t2} hours. Calculate the total distance traveled "
                "and the average speed over the full trip.\nSolution:"
            )
            cat = "math_param"
        else:
            n_items = 12 + i * 3
            cost = 7 + (i % 9)
            budget = n_items * cost + 25
            text = (
                f"Solve step by step: A lab has a budget of ${budget} and purchases {n_items} "
                f"sensors at ${cost} each, plus a $15 shipping fee. How much money remains, "
                "and how many additional sensors could be bought with the remainder?\nSolution:"
            )
            cat = "math_param"
        out.append({"prompt_id": f"gen_{idx:03d}", "category": cat, "prompt": text})

    return out[:n]
