# Quantum_Spectral_Interference



from pathlib import Path
from itertools import combinations
from math import comb
import csv
import random
import time

import numpy as np
from numba import njit, prange, set_num_threads
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)
set_num_threads(4)



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_2986.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_plus_1742.csv"),
)



N = 39
K = 7
RHO = 0.35
REAL_SCALE = 0.12
PHASE_SCALE = np.pi

HALF_LIVES = (16.0, 48.0)
REGULARIZATIONS = (0.01, 0.001)

GRAD_TOL = 2e-5
MAX_ITER = 600
DETAILS = False

INITIAL = np.array(
    [0.30, -0.20, 0.15, 0.10, 0.40, 0.25, -0.30, 0.20],
    dtype=np.float64,
)


def read_csv(path):
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
        except csv.Error:
            dialect = csv.excel

        for line_no, row in enumerate(csv.reader(stream, dialect), 1):
            row = [cell.strip() for cell in row if cell.strip()]
            if not row:
                continue
            if len(row) != K:
                raise ValueError(
                    f"Red {line_no}: potrebno je tacno sedam brojeva."
                )
            try:
                values = [int(cell) for cell in row]
            except ValueError as exc:
                raise ValueError(
                    f"Red {line_no}: CSV mora biti bez zaglavlja."
                ) from exc

            if len(set(values)) != K or min(values) < 1 or max(values) > N:
                raise ValueError(f"Red {line_no}: neispravna kombinacija.")

            rows.append(sorted(value - 1 for value in values))

    result = np.asarray(rows, dtype=np.int64)
    if len(result) < 150:
        raise ValueError("Potrebno je najmanje 150 istorijskih kola.")
    return result


def indicators(draws, n=N):
    result = np.zeros((len(draws), n), dtype=np.float64)
    result[np.arange(len(draws))[:, None], draws] = 1.0
    return result


def select_frequencies(training_draws):
    """
    Frekvencije se odredjuju samo iz dostupnog trening dela.
    Transformacija se primenjuje duz vremena, ne duz oznaka brojeva.
    """
    signal = indicators(training_draws)
    signal -= signal.mean(axis=0, keepdims=True)
    window = np.hanning(len(signal))
    spectrum = np.fft.rfft(signal * window[:, None], axis=0)
    power = np.sum(np.abs(spectrum) ** 2, axis=1)
    frequencies = np.fft.rfftfreq(len(signal))

    selected = []
    for low, high in ((1.0 / 128.0, 1.0 / 16.0),
                      (1.0 / 16.0, 1.0 / 4.0)):
        eligible = np.flatnonzero(
            (frequencies >= low) & (frequencies < high)
        )
        if len(eligible) == 0:
            raise ValueError("Premalo podataka za spektralnu analizu.")
        best = eligible[int(np.argmax(power[eligible]))]
        selected.append(frequencies[best])

    return np.asarray(selected, dtype=np.float64)


def causal_features(draws, frequencies, half_life):
    """
    Karakteristike posle kola t koriste samo kola 0,...,t.
    Kompleksni rezonatori obradjuju promene prisustva brojeva.
    """
    observations = indicators(draws)
    decay = np.exp(-np.log(2.0) / half_life)
    rotations = decay * np.exp(2j * np.pi * frequencies)
    scale = np.sqrt((1.0 - decay * decay) / 2.0)

    state = np.zeros((2, N), dtype=np.complex128)
    features = np.zeros((len(draws), N, 4), dtype=np.float64)

    for t in range(1, len(draws)):
        change = observations[t] - observations[t - 1]
        state = rotations[:, None] * state + change[None, :]

        for mode in range(2):
            features[t, :, 2 * mode] = np.tanh(scale * state[mode].real)
            features[t, :, 2 * mode + 1] = np.tanh(
                scale * state[mode].imag
            )

    return np.ascontiguousarray(features)


@njit
def amplitude_fields(theta, features):
    n = features.shape[0]
    z = np.empty(n, dtype=np.complex128)
    dz = np.zeros((n, 8), dtype=np.complex128)

    for i in range(n):
        real_field = 0.0
        phase_field = 0.0
        for j in range(4):
            real_field += theta[j] * features[i, j]
            phase_field += theta[j + 4] * features[i, j]

        tr = np.tanh(real_field)
        tp = np.tanh(phase_field)

        z[i] = REAL_SCALE * tr + 1j * PHASE_SCALE * tp

        for j in range(4):
            dz[i, j] = (
                REAL_SCALE * (1.0 - tr * tr) * features[i, j]
            )
            dz[i, j + 4] = (
                1j * PHASE_SCALE * (1.0 - tp * tp) * features[i, j]
            )

    return z, dz


@njit
def sample_statistics(theta, features, target, k, rho, count):
    """
    A(S) = 1 + rho * exp(sum(z_i, i in S))
    P(S) = |A(S)|^2 / Z

    Z = C(n,k) + rho^2 e_k(exp(2 Re z))
                  + 2 rho Re e_k(exp(z)).

    e_k je elementarni simetricni polinom.
    Normalizacija ukljucuje sve k-podskupove.
    """
    z, dz = amplitude_fields(theta, features)
    n = len(z)

    ec = np.zeros(k + 1, dtype=np.complex128)
    er = np.zeros(k + 1, dtype=np.float64)
    dc = np.zeros((k + 1, 8), dtype=np.complex128)
    dr = np.zeros((k + 1, 8), dtype=np.float64)
    ec[0] = 1.0
    er[0] = 1.0

    for i in range(n):
        u = np.exp(z[i])
        v = np.exp(2.0 * z[i].real)
        upper = min(k, i + 1)

        for order in range(upper, 0, -1):
            for j in range(8):
                dc[order, j] += (
                    u * dc[order - 1, j]
                    + u * dz[i, j] * ec[order - 1]
                )
                dr[order, j] += (
                    v * dr[order - 1, j]
                    + 2.0 * v * dz[i, j].real * er[order - 1]
                )

            ec[order] += u * ec[order - 1]
            er[order] += v * er[order - 1]

    normalizer = (
        count + rho * rho * er[k] + 2.0 * rho * ec[k].real
    )

    total_z = 0.0j
    total_dz = np.zeros(8, dtype=np.complex128)
    for position in range(k):
        index = target[position]
        total_z += z[index]
        for j in range(8):
            total_dz[j] += dz[index, j]

    branch = rho * np.exp(total_z)
    amplitude = 1.0 + branch
    numerator = amplitude.real ** 2 + amplitude.imag ** 2

    gradient = np.empty(8, dtype=np.float64)

    for j in range(8):
        d_normalizer = (
            rho * rho * dr[k, j] + 2.0 * rho * dc[k, j].real
        )
        d_numerator = (
            2.0 * (np.conjugate(amplitude) * branch * total_dz[j]).real
        )
        gradient[j] = (
            d_normalizer / normalizer - d_numerator / numerator
        )

    loss = np.log(normalizer) - np.log(numerator)
    return loss, gradient, normalizer


@njit(parallel=True)
def batch_statistics(theta, features, targets, k, rho, count):
    size = len(targets)
    losses = np.empty(size, dtype=np.float64)
    gradients = np.empty((size, 8), dtype=np.float64)

    for row in prange(size):
        loss, gradient, _ = sample_statistics(
            theta, features[row], targets[row], k, rho, count
        )
        losses[row] = loss
        gradients[row] = gradient

    return losses, gradients


def objective(theta, features, targets, regularization):
    losses, gradients = batch_statistics(
        theta, features, targets, K, RHO, float(comb(N, K))
    )
    value = (
        float(losses.mean())
        + 0.5 * regularization * float(theta @ theta) / len(theta)
    )
    gradient = (
        gradients.mean(axis=0)
        + regularization * theta / len(theta)
    )

    if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
        raise FloatingPointError("Nefinitan gubitak ili gradijent.")

    return value, gradient


def fit_parameters(features, targets, regularization):
    theta = INITIAL.copy()
    clock = [time.monotonic()]
    iteration = [0]

    def callback(current):
        iteration[0] += 1
        now = time.monotonic()
        if now - clock[0] >= 30.0:
            _, gradient = objective(
                current, features, targets, regularization
            )
            print(
                f"Ucenje: iteracija {iteration[0]} | "
                f"gradijent: {np.max(np.abs(gradient)):.6g}",
                flush=True,
            )
            clock[0] = now

    # Drugi prolaz ponovo gradi aproksimaciju Hesijana.
    # Ne menja funkciju cilja niti prag prihvatanja.
    for attempt in range(2):
        result = minimize(
            objective,
            theta,
            args=(features, targets, regularization),
            jac=True,
            method="BFGS",
            callback=callback,
            options={"gtol": GRAD_TOL, "maxiter": MAX_ITER},
        )

        theta = np.asarray(result.x, dtype=np.float64)
        _, gradient = objective(
            theta, features, targets, regularization
        )
        gradient_norm = float(np.max(np.abs(gradient)))

        if gradient_norm <= GRAD_TOL:
            return theta

        if attempt == 0:
            print(
                f"Nastavak optimizacije: gradijent={gradient_norm:.6g}.",
                flush=True,
            )

    raise RuntimeError(
        f"Optimizacija nije konvergirala; gradijent={gradient_norm:.6g}."
    )


def fit_model(draws, pair_count, half_life, regularization):
    training_draws = draws[:pair_count + 1]
    frequencies = select_frequencies(training_draws)
    features = causal_features(draws, frequencies, half_life)

    theta = fit_parameters(
        features[:pair_count],
        np.ascontiguousarray(draws[1:pair_count + 1]),
        regularization,
    )

    model = {
        "theta": theta,
        "frequencies": frequencies,
        "half_life": half_life,
        "regularization": regularization,
    }
    return model, features


def evaluate(model, features, draws, start, stop):
    losses, _ = batch_statistics(
        model["theta"],
        np.ascontiguousarray(features[start:stop]),
        np.ascontiguousarray(draws[start + 1:stop + 1]),
        K,
        RHO,
        float(comb(N, K)),
    )
    return float(losses.mean())


@njit
def exhaustive_maximum(z, k, rho, max_run):
    """
    Iscrpna pretraga; bez rangiranja pojedinacnih brojeva.
    Ogranicenje max_run primenjuje se samo na NEXT.
    """
    n = len(z)
    choice = np.arange(k, dtype=np.int64)
    best = choice.copy()

    best_score = -1.0
    minimum_score = np.inf
    visited = 0
    permitted = 0

    while True:
        visited += 1
        run = 1
        valid = True

        for j in range(1, k):
            if choice[j] == choice[j - 1] + 1:
                run += 1
                if run > max_run:
                    valid = False
                    break
            else:
                run = 1

        if valid:
            permitted += 1
            total = 0.0j
            for j in range(k):
                total += z[choice[j]]

            amplitude = 1.0 + rho * np.exp(total)
            score = amplitude.real ** 2 + amplitude.imag ** 2

            if score > best_score:
                best_score = score
                best = choice.copy()

            if score < minimum_score:
                minimum_score = score

        position = k - 1
        while position >= 0 and choice[position] == n - k + position:
            position -= 1

        if position < 0:
            break

        choice[position] += 1
        for j in range(position + 1, k):
            choice[j] = choice[j - 1] + 1

    return best, best_score, minimum_score, visited, permitted


def qiskit_check():
    """
    Provera kontrolisane pripreme jednog 6-qubitnog registra
    i koherentnog sabiranja dve grane pomocnim qubitom.

    Sedam registara imaju isti blok. Njihov tenzorski proizvod
    i projekcija na razlicite brojeve racunaju se analiticki;
    ne alocira se statevector od 2^43 amplituda.
    """
    features = np.sin(
        np.arange(N * 4, dtype=np.float64).reshape(N, 4) * 0.173
    )
    z, _ = amplitude_fields(INITIAL, features)

    reference = np.zeros(64, dtype=np.complex128)
    reference[:N] = 1.0 / np.sqrt(N)

    raw = np.exp(z)
    norm = np.linalg.norm(raw)
    learned = np.zeros(64, dtype=np.complex128)
    learned[:N] = raw / norm

    ratio = RHO * norm / np.sqrt(N)

    circuit = QuantumCircuit(7)
    circuit.ry(2.0 * np.arctan(ratio), 0)

    circuit.x(0)
    circuit.append(
        StatePreparation(reference).control(1),
        list(range(7)),
    )
    circuit.x(0)

    circuit.append(
        StatePreparation(learned).control(1),
        list(range(7)),
    )
    circuit.h(0)

    actual = Statevector.from_instruction(circuit).data[::2]
    expected = np.zeros(64, dtype=np.complex128)
    expected[:N] = (
        (1.0 + RHO * raw)
        / np.sqrt(2.0 * N * (1.0 + ratio * ratio))
    )

    if not np.allclose(actual, expected, atol=2e-10, rtol=2e-10):
        raise AssertionError("Qiskit provera interferencije nije prosla.")


def internal_checks():
    n = 9
    k = 3
    features = np.sin(
        np.arange(n * 4, dtype=np.float64).reshape(n, 4) * 0.31
    )
    theta = INITIAL.copy()
    target = np.array([0, 3, 8], dtype=np.int64)
    count = float(comb(n, k))

    loss, gradient, normalizer = sample_statistics(
        theta, features, target, k, RHO, count
    )

    z, _ = amplitude_fields(theta, features)
    all_choices = list(combinations(range(n), k))
    scores = np.array([
        abs(1.0 + RHO * np.exp(z[list(choice)].sum())) ** 2
        for choice in all_choices
    ])

    if not np.isclose(normalizer, scores.sum(), rtol=2e-12):
        raise AssertionError("Normalizacija nije prosla proveru.")

    target_score = abs(
        1.0 + RHO * np.exp(z[target].sum())
    ) ** 2
    expected_loss = np.log(scores.sum()) - np.log(target_score)

    if not np.isclose(loss, expected_loss, atol=2e-12):
        raise AssertionError("NLL nije prosao proveru.")

    epsilon = 1e-5
    for j in range(len(theta)):
        plus = theta.copy()
        minus = theta.copy()
        plus[j] += epsilon
        minus[j] -= epsilon

        lp = sample_statistics(
            plus, features, target, k, RHO, count
        )[0]
        lm = sample_statistics(
            minus, features, target, k, RHO, count
        )[0]
        numerical = (lp - lm) / (2.0 * epsilon)

        if not np.isclose(
            numerical, gradient[j], atol=2e-7, rtol=2e-5
        ):
            raise AssertionError(f"Gradijent nije ispravan: parametar {j}.")

    best, score, _, visited, _ = exhaustive_maximum(z, k, RHO, 4)
    if visited != comb(n, k):
        raise AssertionError("Pretraga nije obisla sve kombinacije.")
    if not np.isclose(score, scores.max(), atol=2e-12):
        raise AssertionError("Pretraga nije nasla maksimum.")

    constant_features = np.ones((n, 4), dtype=np.float64)
    constant_z, _ = amplitude_fields(theta, constant_features)
    constant_scores = np.array([
        abs(1.0 + RHO * np.exp(constant_z[list(choice)].sum())) ** 2
        for choice in all_choices
    ])
    if np.ptp(constant_scores) > 1e-11:
        raise AssertionError("Pronadjena zavisnost od numericke pozicije.")

    permutation = np.array([6, 0, 8, 2, 1, 7, 4, 3, 5])
    inverse = np.argsort(permutation)
    permuted_loss = sample_statistics(
        theta,
        np.ascontiguousarray(features[permutation]),
        np.ascontiguousarray(inverse[target]),
        k,
        RHO,
        count,
    )[0]
    if not np.isclose(loss, permuted_loss, atol=2e-12):
        raise AssertionError("Provera preimenovanja brojeva nije prosla.")

    toy_draws = np.array([
        sorted((t + 5 * j) % N for j in range(K))
        for t in range(60)
    ], dtype=np.int64)
    frequencies = np.array([0.031, 0.137])
    full = causal_features(toy_draws, frequencies, 16.0)
    prefix = causal_features(toy_draws[:35], frequencies, 16.0)
    if not np.array_equal(full[:35], prefix):
        raise AssertionError("Karakteristike narusavaju hronologiju.")

    # Posebna provera zabrane pet uzastopnih u NEXT.
    restricted_z = np.linspace(-0.08, 0.08, 8).astype(np.complex128)
    chosen, chosen_score, _, seen, _ = exhaustive_maximum(
        restricted_z, 5, RHO, 4
    )
    allowed_scores = []
    for candidate in combinations(range(8), 5):
        if all(candidate[j] == candidate[0] + j for j in range(5)):
            continue
        allowed_scores.append(
            abs(
                1.0 + RHO * np.exp(restricted_z[list(candidate)].sum())
            ) ** 2
        )

    if seen != comb(8, 5):
        raise AssertionError("Nepotpuna ogranicena pretraga.")
    if not np.isclose(chosen_score, max(allowed_scores), atol=2e-12):
        raise AssertionError("Ogranicena pretraga nije ispravna.")

    qiskit_check()


def process_csv(path):
    draws = read_csv(path)
    pair_count = len(draws) - 1
    training_end = int(0.70 * pair_count)
    validation_end = int(0.85 * pair_count)

    print()
    print(f"CSV: {path.name}", flush=True)

    candidates = []

    for half_life in HALF_LIVES:
        for regularization in REGULARIZATIONS:
            print(
                f"Ucenje spektra: memorija={half_life:g} | "
                f"reg={regularization:g}.",
                flush=True,
            )
            try:
                model, features = fit_model(
                    draws, training_end, half_life, regularization
                )
                validation_nll = evaluate(
                    model, features, draws, training_end, validation_end
                )
                candidates.append(
                    (validation_nll, half_life, regularization)
                )
            except (RuntimeError, FloatingPointError) as exc:
                print(f"PROVERA: kandidat odbacen: {exc}", flush=True)

    if not candidates:
        raise RuntimeError("Nijedan validacioni kandidat nije prosao.")

    validation_nll, half_life, regularization = min(candidates)

    print(
        f"Validacija NLL: {validation_nll:.6f} | "
        f"memorija: {half_life:g} | reg: {regularization:g}",
        flush=True,
    )

    print("Ucenje modela za test.", flush=True)
    test_model, test_features = fit_model(
        draws, validation_end, half_life, regularization
    )
    test_nll = evaluate(
        test_model, test_features, draws, validation_end, pair_count
    )
    print(f"Test NLL: {test_nll:.6f}", flush=True)

    print("Zavrsno ucenje: svi istorijski prelazi.", flush=True)
    final_model, final_features = fit_model(
        draws, pair_count, half_life, regularization
    )
    z, _ = amplitude_fields(final_model["theta"], final_features[-1])

    print(
        f"Pretraga NEXT: svih {comb(N, K)} kombinacija.",
        flush=True,
    )
    selected, maximum, minimum, visited, permitted = exhaustive_maximum(
        z, K, RHO, 4
    )

    if visited != comb(N, K) or permitted == 0:
        raise RuntimeError("NEXT pretraga nije kompletna.")

    relative_spread = (maximum - minimum) / max(maximum, 1e-300)
    if relative_spread <= 1e-10:
        raise RuntimeError(
            "Raspodela je numericki ravna; NEXT nije razluciv."
        )

    result = (selected + 1).tolist()
    print(f"NEXT: {result}", flush=True)

    if np.array_equal(selected, draws[-1]):
        print("PROVERA: NEXT se poklapa sa poslednjim kolom.", flush=True)

    lower = sum(value <= 19 for value in result)
    if lower >= 6 or lower <= 1:
        print(
            "PROVERA: najmanje sest brojeva je u istoj polovini.",
            flush=True,
        )

    if DETAILS:
        periods = 1.0 / final_model["frequencies"]
        print(f"Uceni periodi: {periods.tolist()}")
        print(f"Relativni raspon NEXT skorova: {relative_spread:.6g}")

    return {
        "path": path,
        "draws": draws,
        "next": tuple(result),
        "z": z,
    }


def main():
    print("Quantum Spectral Interference V1: vremenski spektar i interferencija.")
    print("Sedam 6-qubitnih registara; lokalni analiticki simulator amplituda.")
    print("Kvantni blok proverava Qiskit; ucenje i NEXT pretraga su klasicni.")
    print("Tacan NLL cele sedmorke; koherentan zbir dva puta amplitude.")
    print("NEXT: najvise cetiri uzastopna broja.")
    print("Pokretanje internih provera.", flush=True)

    try:
        internal_checks()
    except Exception as exc:
        print(f"STOP: interna provera nije prosla: {exc}", flush=True)
        return 1

    print("Interne provere: prosle.", flush=True)

    results = []
    failed = False

    for path in FILES:
        try:
            results.append(process_csv(path))
        except KeyboardInterrupt:
            print()
            print("Obrada prekinuta korisnickim zahtevom.", flush=True)
            return 130
        except Exception as exc:
            failed = True
            print(f"STOP za ovaj CSV: {exc}", flush=True)

    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            left = results[i]
            right = results[j]
            if left["next"] != right["next"]:
                continue

            same_input = np.array_equal(left["draws"], right["draws"])
            field_difference = float(
                np.linalg.norm(left["z"] - right["z"])
            )
            print()
            print(
                f"PROVERA: isti NEXT za {left['path'].name} "
                f"i {right['path'].name}.",
                flush=True,
            )
            print(
                f"Isti CSV sadrzaj: {same_input} | "
                f"razlika kompleksnih polja: {field_difference:.6g}",
                flush=True,
            )

    if failed:
        print()
        print("Obrada nije kompletna: neki CSV-ovi nisu prosli provere.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Quantum Spectral Interference V1: vremenski spektar i interferencija.
Sedam 6-qubitnih registara; lokalni analiticki simulator amplituda.
Kvantni blok proverava Qiskit; ucenje i NEXT pretraga su klasicni.
Tacan NLL cele sedmorke; koherentan zbir dva puta amplitude.
NEXT: najvise cetiri uzastopna broja.
Pokretanje internih provera.
Interne provere: prosle.

CSV: loto7_4728_k95.csv
Ucenje spektra: memorija=16 | reg=0.01.
Ucenje spektra: memorija=16 | reg=0.001.
Ucenje spektra: memorija=48 | reg=0.01.
Ucenje spektra: memorija=48 | reg=0.001.
Validacija NLL: 16.550221 | memorija: 16 | reg: 0.01
Ucenje modela za test.
Test NLL: 16.549681
Zavrsno ucenje: svi istorijski prelazi.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [1, 6, 11, 15, 28, 31, 38]

CSV: loto7_4728_k95_loto_2986.csv
Ucenje spektra: memorija=16 | reg=0.01.
Ucenje spektra: memorija=16 | reg=0.001.
Ucenje spektra: memorija=48 | reg=0.01.
Ucenje spektra: memorija=48 | reg=0.001.
Validacija NLL: 16.548622 | memorija: 48 | reg: 0.001
Ucenje modela za test.
Test NLL: 16.551023
Zavrsno ucenje: svi istorijski prelazi.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [8, 10, 12, 14, 15, 22, 32]

CSV: loto7_4728_k95_loto_plus_1742.csv
Ucenje spektra: memorija=16 | reg=0.01.
Ucenje spektra: memorija=16 | reg=0.001.
Ucenje spektra: memorija=48 | reg=0.01.
Ucenje spektra: memorija=48 | reg=0.001.
Validacija NLL: 16.549623 | memorija: 16 | reg: 0.01
Ucenje modela za test.
Test NLL: 16.549120
Zavrsno ucenje: svi istorijski prelazi.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [3, 4, 6, 20, 24, 28, 37]
"""



"""
Spektralno izdvajanje oscilacija i analiza na više vremenskih skala. 

V1 zasnovana na spektralnoj analizi i interferenciji kompleksnih amplituda. 
Frekvencije se biraju iz trening podataka, a model proverava hronološki.
Ne nameću se Rimanove nule brojevima Lota.
"""
