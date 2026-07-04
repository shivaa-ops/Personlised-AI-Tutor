import re

from config import UREG, sp


def is_numerical_question(question):
    has_math_symbol = bool(re.search(r"[=+\-*/^]|\d", question))
    has_numerical_keyword = bool(
        re.search(
            r"solve|calculate|find|numerical|derive|voltage|current|resistance|probability|integrate|differentiate",
            question,
            flags=re.IGNORECASE,
        )
    )
    return has_math_symbol or has_numerical_keyword


def has_unit_token(text):
    unit_pattern = r"\b(v|volt|volts|a|amp|amps|ohm|ohms|w|watt|watts|hz|khz|mhz|ghz|m|cm|mm|km|s|sec|ms|kg|g|n|j|pa|bar|kwh|%)\b"
    return bool(re.search(unit_pattern, text, flags=re.IGNORECASE))


def normalize_unit_token(unit_text):
    if unit_text is None:
        return None

    normalized = unit_text.strip().lower().replace(" ", "_")
    return {
        "ohm": "ohm",
        "ohms": "ohm",
        "omega": "ohm",
        "volt": "volt",
        "volts": "volt",
        "amp": "ampere",
        "amps": "ampere",
        "sec": "second",
        "secs": "second",
        "hr": "hour",
        "hrs": "hour",
    }.get(normalized, normalized)


def parse_conversion_question(question):
    pattern = r"(?:convert|change)\s+([-+]?\d*\.?\d+)\s*([a-zA-Z%_]+)\s+(?:to|into|in)\s+([a-zA-Z%_]+)"
    match = re.search(pattern, question, flags=re.IGNORECASE)
    if not match:
        return None
    value = float(match.group(1))
    from_unit = normalize_unit_token(match.group(2))
    to_unit = normalize_unit_token(match.group(3))
    return value, from_unit, to_unit


def parse_math_expression(question):
    if re.fullmatch(r"[\d\s\+\-\*\/\^\(\)\.]+", question.strip()):
        return question.strip().replace("^", "**")

    patterns = [
        r"(?:calculate|compute|evaluate|solve)\s*[:\-]?\s*([\d\s\+\-\*\/\^\(\)\.]+)",
        r"([\d\s\+\-\*\/\^\(\)\.]+)\s*=\s*\?",
    ]
    for pattern in patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip().replace("^", "**")
    return None


def extract_equation_candidates(text):
    candidates = []
    lines = text.splitlines()
    for line in lines:
        clean = line.strip()
        if len(clean) < 5:
            continue
        if clean.count("=") != 1:
            continue
        if not re.search(r"[A-Za-z]", clean):
            continue
        if re.search(r"https?://", clean, flags=re.IGNORECASE):
            continue
        sanitized = clean.replace("^", "**").replace("−", "-")
        if re.fullmatch(r"[A-Za-z0-9_\s\+\-\*/\(\)\.=,:]+", sanitized):
            candidates.append(sanitized)
    return candidates


def parse_given_symbol_values(question):
    given = {}
    for match in re.finditer(r"\b([A-Za-z]{1,4})\b\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", question):
        symbol = match.group(1)
        try:
            given[symbol] = float(match.group(2))
        except ValueError:
            continue
    return given


def detect_unknown_symbol_from_question(question, available_symbols):
    explicit_patterns = [
        r"(?:find|calculate|compute|determine)\s+([A-Za-z]{1,4})\b",
        r"what\s+is\s+([A-Za-z]{1,4})\b",
    ]
    for pattern in explicit_patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if match:
            token = match.group(1)
            for symbol in available_symbols:
                if symbol.lower() == token.lower():
                    return symbol

    for symbol in available_symbols:
        if re.search(rf"\b{re.escape(symbol)}\s*\?", question, flags=re.IGNORECASE):
            return symbol
    return None


def solve_from_retrieved_equations(question, docs):
    if sp is None:
        return None

    given_values = parse_given_symbol_values(question)
    equation_records = []

    for doc in docs:
        page_text = getattr(doc, "page_content", "")
        if not page_text:
            continue
        equations = extract_equation_candidates(page_text)
        if not equations:
            continue
        metadata = getattr(doc, "metadata", {}) or {}
        source = metadata.get("source", "unknown source")
        location = metadata.get("location", "unknown location")
        for equation_text in equations:
            equation_records.append(
                {
                    "equation": equation_text,
                    "source": source,
                    "location": location,
                }
            )

    if not equation_records:
        return None

    all_symbols = set()
    parsed_equations = []

    for record in equation_records:
        equation_text = record["equation"]
        lhs_text, rhs_text = equation_text.split("=", 1)
        try:
            token_names = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", equation_text))
            protected = {"pi", "E"}
            local_symbols = {token: sp.Symbol(token) for token in token_names if token not in protected}
            lhs_expr = sp.sympify(lhs_text.strip(), locals=local_symbols)
            rhs_expr = sp.sympify(rhs_text.strip(), locals=local_symbols)
            eq_obj = sp.Eq(lhs_expr, rhs_expr)
        except Exception:
            continue

        symbols_in_eq = sorted(eq_obj.free_symbols, key=lambda sym: sym.name)
        if len(symbols_in_eq) < 2:
            continue
        parsed_equations.append((eq_obj, symbols_in_eq, record))
        for sym in symbols_in_eq:
            all_symbols.add(sym.name)

    if not parsed_equations:
        return None

    target_symbol_name = detect_unknown_symbol_from_question(question, sorted(all_symbols))

    if target_symbol_name is None:
        for _, symbols_in_eq, _ in parsed_equations:
            names = [sym.name for sym in symbols_in_eq]
            missing = [name for name in names if name not in given_values]
            if len(missing) == 1:
                target_symbol_name = missing[0]
                break

    if target_symbol_name is None:
        return None

    for eq_obj, symbols_in_eq, record in parsed_equations:
        symbol_names = [sym.name for sym in symbols_in_eq]
        if target_symbol_name not in symbol_names:
            continue

        required = [name for name in symbol_names if name != target_symbol_name]
        if not all(name in given_values for name in required):
            continue

        subs_map = {sp.Symbol(name): given_values[name] for name in required}
        target_symbol = sp.Symbol(target_symbol_name)
        try:
            solved = sp.solve(eq_obj.subs(subs_map), target_symbol)
        except Exception:
            continue

        if not solved:
            continue

        value = solved[0]
        try:
            numeric_value = float(sp.N(value))
        except Exception:
            continue

        detail = (
            f"From source equation: {record['equation']} | "
            f"Using {', '.join(f'{k}={v}' for k, v in sorted(subs_map.items(), key=lambda kv: str(kv[0])))} | "
            f"Solved {target_symbol_name} = {numeric_value:.10g}"
        )

        return {
            "mode": "retrieved-equation-solver",
            "value": numeric_value,
            "unit": None,
            "detail": detail,
            "source": f"{record['source']} ({record['location']})",
        }

    return None


def extract_first_number(text):
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def extract_value_by_aliases(question, aliases):
    escaped_aliases = []
    for alias in aliases:
        token = re.escape(alias)
        if re.fullmatch(r"[A-Za-z]+", alias):
            token = rf"\b{token}\b"
        escaped_aliases.append(token)
    alias_group = "|".join(escaped_aliases)
    patterns = [
        rf"(?:{alias_group})\s*(?:=|is|:)?\s*([-+]?\d*\.?\d+)\s*([a-zA-Z%_]+)?",
        rf"([-+]?\d*\.?\d+)\s*([a-zA-Z%_]+)?\s*(?:{alias_group})",
    ]

    for pattern in patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if match:
            value = float(match.group(1))
            unit = match.group(2).strip() if match.group(2) else None
            return value, unit
    return None


def extract_symbol_assignment(question, symbol):
    pattern = rf"\b{re.escape(symbol)}\b\s*=\s*([-+]?\d*\.?\d+)\s*([a-zA-Z%_]+)?"
    match = re.search(pattern, question, flags=re.IGNORECASE)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2).strip() if match.group(2) else None
    return value, unit


def detect_target_variable(question, target_map):
    lowered = question.lower()
    for variable, aliases in target_map.items():
        for alias in aliases:
            if alias in lowered:
                return variable
    return None


def solve_ohms_law(question):
    if re.search(r"\b(power|watt|watts)\b", question, flags=re.IGNORECASE):
        return None

    alias_map = {
        "V": ["voltage", "potential"],
        "I": ["current"],
        "R": ["resistance"],
    }
    target_map = {
        "V": ["find voltage", "calculate voltage", "what is voltage", "voltage?", "v?"],
        "I": ["find current", "calculate current", "what is current", "current?", "i?"],
        "R": ["find resistance", "calculate resistance", "what is resistance", "resistance?", "r?"],
    }

    values = {}
    for variable, aliases in alias_map.items():
        parsed = extract_value_by_aliases(question, aliases)
        if parsed:
            values[variable] = parsed[0]
        symbol_parsed = extract_symbol_assignment(question, variable)
        if symbol_parsed:
            values[variable] = symbol_parsed[0]

    if len(values) < 2:
        return None

    target = detect_target_variable(question, target_map)
    if target is None:
        missing = [symbol for symbol in ["V", "I", "R"] if symbol not in values]
        target = missing[0] if len(missing) == 1 else None
    if target is None:
        return None

    try:
        if target == "V" and "I" in values and "R" in values:
            result_value = values["I"] * values["R"]
            return {
                "mode": "word-problem-ohms-law",
                "value": result_value,
                "unit": "volt",
                "detail": f"Ohm's Law: V = I * R = {values['I']} * {values['R']} = {result_value:.10g} volt",
            }
        if target == "I" and "V" in values and "R" in values and values["R"] != 0:
            result_value = values["V"] / values["R"]
            return {
                "mode": "word-problem-ohms-law",
                "value": result_value,
                "unit": "ampere",
                "detail": f"Ohm's Law: I = V / R = {values['V']} / {values['R']} = {result_value:.10g} ampere",
            }
        if target == "R" and "V" in values and "I" in values and values["I"] != 0:
            result_value = values["V"] / values["I"]
            return {
                "mode": "word-problem-ohms-law",
                "value": result_value,
                "unit": "ohm",
                "detail": f"Ohm's Law: R = V / I = {values['V']} / {values['I']} = {result_value:.10g} ohm",
            }
    except Exception:
        return None

    return None


def solve_power_relation(question):
    alias_map = {
        "P": ["power", "watt"],
        "V": ["voltage", "potential"],
        "I": ["current"],
    }
    target_map = {
        "P": ["find power", "calculate power", "what is power", "power?", "p?"],
        "V": ["find voltage", "calculate voltage", "what is voltage", "voltage?", "v?"],
        "I": ["find current", "calculate current", "what is current", "current?", "i?"],
    }

    values = {}
    for variable, aliases in alias_map.items():
        parsed = extract_value_by_aliases(question, aliases)
        if parsed:
            values[variable] = parsed[0]
        symbol_parsed = extract_symbol_assignment(question, variable)
        if symbol_parsed:
            values[variable] = symbol_parsed[0]

    if len(values) < 2:
        return None

    target = detect_target_variable(question, target_map)
    if target is None:
        missing = [symbol for symbol in ["P", "V", "I"] if symbol not in values]
        target = missing[0] if len(missing) == 1 else None
    if target is None:
        return None

    try:
        if target == "P" and "V" in values and "I" in values:
            result_value = values["V"] * values["I"]
            return {
                "mode": "word-problem-power",
                "value": result_value,
                "unit": "watt",
                "detail": f"Power: P = V * I = {values['V']} * {values['I']} = {result_value:.10g} watt",
            }
        if target == "V" and "P" in values and "I" in values and values["I"] != 0:
            result_value = values["P"] / values["I"]
            return {
                "mode": "word-problem-power",
                "value": result_value,
                "unit": "volt",
                "detail": f"Power: V = P / I = {values['P']} / {values['I']} = {result_value:.10g} volt",
            }
        if target == "I" and "P" in values and "V" in values and values["V"] != 0:
            result_value = values["P"] / values["V"]
            return {
                "mode": "word-problem-power",
                "value": result_value,
                "unit": "ampere",
                "detail": f"Power: I = P / V = {values['P']} / {values['V']} = {result_value:.10g} ampere",
            }
    except Exception:
        return None

    return None


def solve_force_relation(question):
    alias_map = {
        "F": ["force", "newton"],
        "m": ["mass"],
        "a": ["acceleration"],
    }
    target_map = {
        "F": ["find force", "calculate force", "what is force", "force?", "f?"],
        "m": ["find mass", "calculate mass", "what is mass", "mass?", "m?"],
        "a": ["find acceleration", "calculate acceleration", "what is acceleration", "acceleration?", "a?"],
    }

    values = {}
    for variable, aliases in alias_map.items():
        parsed = extract_value_by_aliases(question, aliases)
        if parsed:
            values[variable] = parsed[0]
        symbol_parsed = extract_symbol_assignment(question, variable)
        if symbol_parsed:
            values[variable] = symbol_parsed[0]

    if len(values) < 2:
        return None

    target = detect_target_variable(question, target_map)
    if target is None:
        missing = [symbol for symbol in ["F", "m", "a"] if symbol not in values]
        target = missing[0] if len(missing) == 1 else None
    if target is None:
        return None

    try:
        if target == "F" and "m" in values and "a" in values:
            result_value = values["m"] * values["a"]
            return {
                "mode": "word-problem-force",
                "value": result_value,
                "unit": "newton",
                "detail": f"Newton's 2nd Law: F = m * a = {values['m']} * {values['a']} = {result_value:.10g} newton",
            }
        if target == "m" and "F" in values and "a" in values and values["a"] != 0:
            result_value = values["F"] / values["a"]
            return {
                "mode": "word-problem-force",
                "value": result_value,
                "unit": "kilogram",
                "detail": f"Newton's 2nd Law: m = F / a = {values['F']} / {values['a']} = {result_value:.10g} kilogram",
            }
        if target == "a" and "F" in values and "m" in values and values["m"] != 0:
            result_value = values["F"] / values["m"]
            return {
                "mode": "word-problem-force",
                "value": result_value,
                "unit": "meter / second ** 2",
                "detail": f"Newton's 2nd Law: a = F / m = {values['F']} / {values['m']} = {result_value:.10g} m/s^2",
            }
    except Exception:
        return None

    return None


def solve_linear_motion(question):
    alias_map = {
        "u": ["initial velocity"],
        "v": ["final velocity", "velocity"],
        "a": ["acceleration"],
        "t": ["time"],
    }
    target_map = {
        "v": ["find final velocity", "calculate final velocity", "find velocity", "final velocity?", "velocity?", "v?"],
        "u": ["find initial velocity", "calculate initial velocity", "initial velocity?", "u?"],
        "a": ["find acceleration", "calculate acceleration", "acceleration?", "a?"],
        "t": ["find time", "calculate time", "time?", "t?"],
    }

    values = {}
    for variable, aliases in alias_map.items():
        parsed = extract_value_by_aliases(question, aliases)
        if parsed:
            values[variable] = parsed[0]
        symbol_parsed = extract_symbol_assignment(question, variable)
        if symbol_parsed:
            values[variable] = symbol_parsed[0]

    if len(values) < 3:
        return None

    target = detect_target_variable(question, target_map)
    if target is None:
        missing = [symbol for symbol in ["u", "v", "a", "t"] if symbol not in values]
        target = missing[0] if len(missing) == 1 else None
    if target is None:
        return None

    try:
        if target == "v" and all(key in values for key in ["u", "a", "t"]):
            result_value = values["u"] + values["a"] * values["t"]
            return {
                "mode": "word-problem-linear-motion",
                "value": result_value,
                "unit": "meter / second",
                "detail": f"v = u + a*t = {values['u']} + {values['a']}*{values['t']} = {result_value:.10g} m/s",
            }
        if target == "u" and all(key in values for key in ["v", "a", "t"]):
            result_value = values["v"] - values["a"] * values["t"]
            return {
                "mode": "word-problem-linear-motion",
                "value": result_value,
                "unit": "meter / second",
                "detail": f"u = v - a*t = {values['v']} - {values['a']}*{values['t']} = {result_value:.10g} m/s",
            }
        if target == "a" and all(key in values for key in ["v", "u", "t"]) and values["t"] != 0:
            result_value = (values["v"] - values["u"]) / values["t"]
            return {
                "mode": "word-problem-linear-motion",
                "value": result_value,
                "unit": "meter / second ** 2",
                "detail": f"a = (v-u)/t = ({values['v']} - {values['u']})/{values['t']} = {result_value:.10g} m/s^2",
            }
        if target == "t" and all(key in values for key in ["v", "u", "a"]) and values["a"] != 0:
            result_value = (values["v"] - values["u"]) / values["a"]
            return {
                "mode": "word-problem-linear-motion",
                "value": result_value,
                "unit": "second",
                "detail": f"t = (v-u)/a = ({values['v']} - {values['u']})/{values['a']} = {result_value:.10g} second",
            }
    except Exception:
        return None

    return None


def run_numeric_tool(question):
    if not is_numerical_question(question):
        return None

    lowered = question.lower()
    if re.search(r"\b(power|watt|watts)\b", lowered):
        word_problem_solvers = [solve_power_relation, solve_ohms_law, solve_force_relation, solve_linear_motion]
    elif re.search(r"\b(force|mass|acceleration|newton)\b", lowered):
        word_problem_solvers = [solve_force_relation, solve_linear_motion, solve_ohms_law, solve_power_relation]
    elif re.search(r"\b(velocity|time|motion|speed|acceleration)\b", lowered):
        word_problem_solvers = [solve_linear_motion, solve_force_relation, solve_ohms_law, solve_power_relation]
    else:
        word_problem_solvers = [solve_ohms_law, solve_power_relation, solve_force_relation, solve_linear_motion]

    for solver in word_problem_solvers:
        result = solver(question)
        if result:
            return result

    conversion = parse_conversion_question(question)
    if conversion and UREG is not None:
        value, from_unit, to_unit = conversion
        try:
            result = (value * UREG(from_unit)).to(to_unit)
            return {
                "mode": "unit-conversion",
                "value": float(result.magnitude),
                "unit": str(result.units),
                "detail": f"{value} {from_unit} = {result.magnitude:.8g} {result.units}",
            }
        except Exception:
            pass

    expression = parse_math_expression(question)
    if expression and sp is not None:
        try:
            expr = sp.sympify(expression)
            numeric = float(sp.N(expr))
            return {
                "mode": "symbolic-eval",
                "value": numeric,
                "unit": None,
                "detail": f"Expression: {expression} = {numeric:.10g}",
            }
        except Exception:
            return None

    return None
