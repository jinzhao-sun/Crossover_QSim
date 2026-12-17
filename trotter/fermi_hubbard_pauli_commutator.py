"""
Fermi-Hubbard Model: Pauli Operator Algebra for Commutators

This module implements symbolic Pauli operator algebra to compute commutators
of the 1D Fermi-Hubbard Hamiltonian without using matrix representations.

Based on: "Trotter error with commutator scaling for the Fermi-Hubbard model"
          (Schubert & Mendl, 2023)

Author: Generated for research project
"""

import numpy as np
from collections import defaultdict
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
from functools import reduce
import openfermion as of


# =============================================================================
# Part 1: Symbolic Pauli Operator Algebra
# =============================================================================

@dataclass(frozen=True)
class PauliString:
    """
    Represents a single Pauli string (tensor product of Pauli operators).

    The operators dict maps qubit index -> Pauli operator ('I', 'X', 'Y', 'Z').
    Identity operators are implicitly assumed for qubits not in the dict.
    """
    operators: Tuple[Tuple[int, str], ...]  # Immutable representation

    @classmethod
    def from_dict(cls, op_dict: Dict[int, str]) -> 'PauliString':
        """Create PauliString from a dictionary {qubit: pauli}."""
        # Filter out identities and sort by qubit index
        filtered = {k: v for k, v in op_dict.items() if v != 'I'}
        return cls(tuple(sorted(filtered.items())))

    @classmethod
    def from_string(cls, s: str, start_qubit: int = 0) -> 'PauliString':
        """Create PauliString from string like 'XZY' starting at start_qubit."""
        ops = {start_qubit + i: p for i, p in enumerate(s) if p != 'I'}
        return cls.from_dict(ops)

    def to_dict(self) -> Dict[int, str]:
        """Convert to dictionary representation."""
        return dict(self.operators)

    def get(self, qubit: int) -> str:
        """Get Pauli operator at given qubit (returns 'I' if not present)."""
        d = self.to_dict()
        return d.get(qubit, 'I')

    @property
    def qubits(self) -> List[int]:
        """Return list of qubits with non-identity operators."""
        return [q for q, _ in self.operators]

    @property
    def weight(self) -> int:
        """Return Pauli weight (number of non-identity operators)."""
        return len(self.operators)

    def __repr__(self) -> str:
        if not self.operators:
            return "I"
        return " ".join(f"{p}_{q}" for q, p in self.operators)


class PauliSum:
    """
    Represents a sum of Pauli strings with complex coefficients.

    Internal representation: Dict[PauliString, complex]
    """

    def __init__(self, terms: Optional[Dict[PauliString, complex]] = None):
        self.terms: Dict[PauliString, complex] = defaultdict(complex)
        if terms:
            for ps, coeff in terms.items():
                if abs(coeff) > 1e-14:  # Filter near-zero terms
                    self.terms[ps] = coeff

    @classmethod
    def from_pauli_string(cls, ps: PauliString, coeff: complex = 1.0) -> 'PauliSum':
        """Create PauliSum from a single PauliString."""
        return cls({ps: coeff})

    @classmethod
    def identity(cls, coeff: complex = 1.0) -> 'PauliSum':
        """Create identity operator."""
        return cls({PauliString.from_dict({}): coeff})

    @classmethod
    def single_pauli(cls, qubit: int, pauli: str, coeff: complex = 1.0) -> 'PauliSum':
        """Create single Pauli operator on one qubit."""
        return cls({PauliString.from_dict({qubit: pauli}): coeff})

    def __add__(self, other: 'PauliSum') -> 'PauliSum':
        result = PauliSum(dict(self.terms))
        for ps, coeff in other.terms.items():
            result.terms[ps] += coeff
            if abs(result.terms[ps]) < 1e-14:
                del result.terms[ps]
        return result

    def __sub__(self, other: 'PauliSum') -> 'PauliSum':
        return self + (other * (-1.0))

    def __mul__(self, scalar: complex) -> 'PauliSum':
        """Scalar multiplication."""
        return PauliSum({ps: coeff * scalar for ps, coeff in self.terms.items()})

    def __rmul__(self, scalar: complex) -> 'PauliSum':
        return self.__mul__(scalar)

    def __neg__(self) -> 'PauliSum':
        return self * (-1.0)

    def __repr__(self) -> str:
        if not self.terms:
            return "0"
        parts = []
        for ps, coeff in self.terms.items():
            if abs(coeff.imag) < 1e-14:
                coeff_str = f"{coeff.real:.4g}"
            elif abs(coeff.real) < 1e-14:
                coeff_str = f"{coeff.imag:.4g}i"
            else:
                coeff_str = f"({coeff.real:.4g}+{coeff.imag:.4g}i)"
            parts.append(f"{coeff_str} * {ps}")
        return " + ".join(parts)

    def simplify(self) -> 'PauliSum':
        """Remove near-zero terms."""
        return PauliSum({ps: c for ps, c in self.terms.items() if abs(c) > 1e-14})

    @property
    def num_terms(self) -> int:
        return len(self.terms)


# =============================================================================
# Part 2: Pauli Multiplication Rules
# =============================================================================

# Single Pauli multiplication table: (P1, P2) -> (result_pauli, phase)
# P1 * P2 = phase * result_pauli
PAULI_MULT_TABLE = {
    ('I', 'I'): ('I', 1),
    ('I', 'X'): ('X', 1),
    ('I', 'Y'): ('Y', 1),
    ('I', 'Z'): ('Z', 1),
    ('X', 'I'): ('X', 1),
    ('X', 'X'): ('I', 1),
    ('X', 'Y'): ('Z', 1j),
    ('X', 'Z'): ('Y', -1j),
    ('Y', 'I'): ('Y', 1),
    ('Y', 'X'): ('Z', -1j),
    ('Y', 'Y'): ('I', 1),
    ('Y', 'Z'): ('X', 1j),
    ('Z', 'I'): ('Z', 1),
    ('Z', 'X'): ('Y', 1j),
    ('Z', 'Y'): ('X', -1j),
    ('Z', 'Z'): ('I', 1),
}


def multiply_pauli_strings(ps1: PauliString, ps2: PauliString) -> Tuple[PauliString, complex]:
    """
    Multiply two Pauli strings: ps1 * ps2 = phase * result

    Uses the rule: sigma_a * sigma_b = delta_ab * I + i * epsilon_abc * sigma_c
    """
    all_qubits = set(ps1.qubits) | set(ps2.qubits)
    result_ops = {}
    total_phase = 1.0

    for q in all_qubits:
        p1 = ps1.get(q)
        p2 = ps2.get(q)
        result_p, phase = PAULI_MULT_TABLE[(p1, p2)]
        total_phase *= phase
        if result_p != 'I':
            result_ops[q] = result_p

    return PauliString.from_dict(result_ops), total_phase


def multiply_pauli_sums(psum1: PauliSum, psum2: PauliSum) -> PauliSum:
    """Multiply two PauliSums."""
    result = PauliSum()
    for ps1, c1 in psum1.terms.items():
        for ps2, c2 in psum2.terms.items():
            result_ps, phase = multiply_pauli_strings(ps1, ps2)
            result.terms[result_ps] += c1 * c2 * phase
    return result.simplify()


def commutator(A: PauliSum, B: PauliSum) -> PauliSum:
    """Compute commutator [A, B] = AB - BA using Pauli algebra."""
    AB = multiply_pauli_sums(A, B)
    BA = multiply_pauli_sums(B, A)
    return (AB - BA).simplify()


def anticommutator(A: PauliSum, B: PauliSum) -> PauliSum:
    """Compute anticommutator {A, B} = AB + BA."""
    AB = multiply_pauli_sums(A, B)
    BA = multiply_pauli_sums(B, A)
    return (AB + BA).simplify()


# =============================================================================
# Part 2b: Norm Computation from Pauli Coefficients
# =============================================================================

def pauli_one_norm(psum: PauliSum) -> float:
    """
    Compute the Pauli 1-norm: sum of absolute values of coefficients.

    ||H||_1 = sum_i |c_i| for H = sum_i c_i P_i

    This is an upper bound on the spectral (operator) norm: ||H||_op <= ||H||_1

    Useful for worst-case Trotter error analysis on large systems where
    matrix representation is infeasible.

    Args:
        psum: PauliSum representation of the operator

    Returns:
        float: The Pauli 1-norm
    """
    return sum(abs(coeff) for coeff in psum.terms.values())


def pauli_frobenius_norm(psum: PauliSum, n_qubits: int) -> float:
    """
    Compute the Frobenius norm from Pauli coefficients.

    For H = sum_i c_i P_i where P_i are Pauli strings:
    ||H||_F = sqrt(d) * sqrt(sum_i |c_i|^2) where d = 2^n_qubits

    This uses the orthogonality of Pauli matrices: Tr(P_i^dag P_j) = d * delta_ij

    Args:
        psum: PauliSum representation
        n_qubits: Number of qubits (determines dimension d = 2^n_qubits)

    Returns:
        float: The Frobenius norm
    """
    d = 2 ** n_qubits
    sum_sq = sum(abs(coeff)**2 for coeff in psum.terms.values())
    return np.sqrt(d) * np.sqrt(sum_sq)


def normalized_schatten_2_norm(psum: PauliSum) -> float:
    """
    Compute the normalized Schatten 2-norm (Frobenius norm / sqrt(dimension)).

    ||H||_{S2,norm} = ||H||_F / sqrt(d) = sqrt(sum_i |c_i|^2)

    This represents the "average-case" operator magnitude and can be computed
    efficiently from Pauli coefficients without constructing the full matrix.

    Useful for average-case Trotter error analysis.

    Args:
        psum: PauliSum representation

    Returns:
        float: The normalized Schatten 2-norm
    """
    sum_sq = sum(abs(coeff)**2 for coeff in psum.terms.values())
    return np.sqrt(sum_sq)


# =============================================================================
# Part 3: 1D Fermi-Hubbard Hamiltonian in Pauli Form
# =============================================================================

class FermiHubbardPauli:
    """
    1D Fermi-Hubbard model in Pauli representation using Jordan-Wigner transformation.

    Uses interleaved spin ordering:
    - Qubit 2i:   site i, spin-up
    - Qubit 2i+1: site i, spin-down

    Parameters:
        n: Number of lattice sites
        v: Hopping amplitude (default: -1.0)
        u: On-site interaction strength (default: 1.0)
        pbc: Periodic boundary conditions (default: False)
    """

    def __init__(self, n: int, v: float = -1.0, u: float = 1.0, pbc: bool = False):
        self.n = n
        self.n_qubits = 2 * n
        self.v = v
        self.u = u
        self.pbc = pbc

        # Build Hamiltonian components
        self.H1 = self._build_H1()  # Even-odd hopping
        self.H2 = self._build_H2()  # Odd-even hopping
        self.H3 = self._build_H3()  # On-site interaction
        self.H_hopping = self.H1 + self.H2
        self.H_total = self.H1 + self.H2 + self.H3

    def _qubit_index(self, site: int, spin: str) -> int:
        """Map (site, spin) to qubit index."""
        return 2 * site + (0 if spin == 'up' else 1)

    def _hopping_term(self, site_i: int, site_j: int, spin: str) -> PauliSum:
        """
        Build hopping term h_{ij,sigma} in Pauli form.

        h_{ij,sigma} = (1/2)(X_i Z_{i+1}...Z_{j-1} X_j + Y_i Z_{i+1}...Z_{j-1} Y_j)
        """
        qi = self._qubit_index(site_i, spin)
        qj = self._qubit_index(site_j, spin)

        # Ensure qi < qj
        if qi > qj:
            qi, qj = qj, qi

        # Build Z-string between qi and qj
        z_qubits = list(range(qi + 1, qj))

        # X_i (Z-string) X_j term
        xx_ops = {qi: 'X', qj: 'X'}
        for zq in z_qubits:
            xx_ops[zq] = 'Z'
        xx_term = PauliSum.from_pauli_string(PauliString.from_dict(xx_ops), 0.5)

        # Y_i (Z-string) Y_j term
        yy_ops = {qi: 'Y', qj: 'Y'}
        for zq in z_qubits:
            yy_ops[zq] = 'Z'
        yy_term = PauliSum.from_pauli_string(PauliString.from_dict(yy_ops), 0.5)

        return xx_term + yy_term

    def _build_H1(self) -> PauliSum:
        """Build H1: even-odd hopping terms."""
        H1 = PauliSum()
        even_sites = range(0, self.n - 1, 2) if not self.pbc else range(0, self.n, 2)

        for i in even_sites:
            j = (i + 1) % self.n
            # Spin-up hopping
            H1 = H1 + self._hopping_term(i, j, 'up') * self.v
            # Spin-down hopping
            H1 = H1 + self._hopping_term(i, j, 'down') * self.v

        return H1.simplify()

    def _build_H2(self) -> PauliSum:
        """Build H2: odd-even hopping terms."""
        H2 = PauliSum()
        odd_sites = range(1, self.n - 1, 2) if not self.pbc else range(1, self.n, 2)

        for i in odd_sites:
            j = (i + 1) % self.n
            # Spin-up hopping
            H2 = H2 + self._hopping_term(i, j, 'up') * self.v
            # Spin-down hopping
            H2 = H2 + self._hopping_term(i, j, 'down') * self.v

        return H2.simplify()

    def _onsite_term(self, site: int) -> PauliSum:
        """
        Build on-site interaction term n_{i,up} * n_{i,down}.

        n_{i,up} * n_{i,down} = (1/4)(I - Z_{2i} - Z_{2i+1} + Z_{2i}Z_{2i+1})
        """
        q_up = self._qubit_index(site, 'up')
        q_down = self._qubit_index(site, 'down')

        # Identity term
        I_term = PauliSum.identity(0.25)

        # -Z_{2i} term
        Z_up = PauliSum.single_pauli(q_up, 'Z', -0.25)

        # -Z_{2i+1} term
        Z_down = PauliSum.single_pauli(q_down, 'Z', -0.25)

        # +Z_{2i}Z_{2i+1} term
        ZZ_term = PauliSum.from_pauli_string(
            PauliString.from_dict({q_up: 'Z', q_down: 'Z'}), 0.25
        )

        return I_term + Z_up + Z_down + ZZ_term

    def _build_H3(self) -> PauliSum:
        """Build H3: on-site interaction terms."""
        H3 = PauliSum()
        for site in range(self.n):
            H3 = H3 + self._onsite_term(site) * self.u
        return H3.simplify()

    def get_individual_terms(self) -> List[PauliSum]:
        """Return list of individual Pauli terms for detailed analysis."""
        terms = []

        # Hopping terms from H1
        even_sites = range(0, self.n - 1, 2) if not self.pbc else range(0, self.n, 2)
        for i in even_sites:
            j = (i + 1) % self.n
            terms.append(self._hopping_term(i, j, 'up') * self.v)
            terms.append(self._hopping_term(i, j, 'down') * self.v)

        # Hopping terms from H2
        odd_sites = range(1, self.n - 1, 2) if not self.pbc else range(1, self.n, 2)
        for i in odd_sites:
            j = (i + 1) % self.n
            terms.append(self._hopping_term(i, j, 'up') * self.v)
            terms.append(self._hopping_term(i, j, 'down') * self.v)

        # On-site terms from H3
        for site in range(self.n):
            terms.append(self._onsite_term(site) * self.u)

        return terms

    def to_matrix(self) -> np.ndarray:
        """Convert Pauli representation to matrix (for verification)."""
        dim = 2 ** self.n_qubits
        H_matrix = np.zeros((dim, dim), dtype=complex)

        # Pauli matrices
        I = np.array([[1, 0], [0, 1]], dtype=complex)
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        pauli_dict = {'I': I, 'X': X, 'Y': Y, 'Z': Z}

        for ps, coeff in self.H_total.terms.items():
            # Build tensor product
            ops = [pauli_dict[ps.get(q)] for q in range(self.n_qubits)]
            term_matrix = reduce(np.kron, ops)
            H_matrix += coeff * term_matrix

        return H_matrix


# =============================================================================
# Part 4: Fermionic Representation using OpenFermion
# =============================================================================

class FermiHubbardFermionic:
    """
    1D Fermi-Hubbard model using OpenFermion's fermionic operators.
    """

    def __init__(self, n: int, v: float = -1.0, u: float = 1.0, pbc: bool = False):
        self.n = n
        self.n_qubits = 2 * n
        self.v = v
        self.u = u
        self.pbc = pbc

        # Build using OpenFermion
        # OpenFermion's fermi_hubbard uses (x_dim, y_dim) for 2D lattice
        # For 1D: use (1, n) or (n, 1)
        self.h_fop = of.fermi_hubbard(1, n, tunneling=-v, coulomb=u, periodic=pbc)
        self.h_sparse = of.get_sparse_operator(self.h_fop, n_qubits=self.n_qubits)

    def to_matrix(self) -> np.ndarray:
        """Convert to dense matrix."""
        return self.h_sparse.toarray()

    def to_pauli_sum(self) -> 'PauliSum':
        """Convert OpenFermion operator to our PauliSum representation."""
        # Use Jordan-Wigner transformation
        qubit_op = of.jordan_wigner(self.h_fop)

        pauli_sum = PauliSum()
        for term, coeff in qubit_op.terms.items():
            if abs(coeff) < 1e-14:
                continue

            if len(term) == 0:
                # Identity term
                pauli_sum.terms[PauliString.from_dict({})] += coeff
            else:
                ops = {}
                for qubit, pauli in term:
                    ops[qubit] = pauli
                pauli_sum.terms[PauliString.from_dict(ops)] += coeff

        return pauli_sum.simplify()


# =============================================================================
# Part 5: Commutator Analysis and Verification
# =============================================================================

def analyze_commutators(model: FermiHubbardPauli, verbose: bool = True):
    """
    Analyze commutators of the Fermi-Hubbard Hamiltonian components.
    """
    results = {}

    if verbose:
        print("=" * 70)
        print("Commutator Analysis for 1D Fermi-Hubbard Model")
        print(f"n = {model.n} sites, {model.n_qubits} qubits")
        print(f"v = {model.v}, u = {model.u}")
        print("=" * 70)

    # [H1, H2] - commutator between even-odd and odd-even hopping
    comm_H1_H2 = commutator(model.H1, model.H2)
    results['[H1, H2]'] = comm_H1_H2
    if verbose:
        print(f"\n[H1, H2] (hopping-hopping commutator):")
        print(f"  Number of terms: {comm_H1_H2.num_terms}")
        if comm_H1_H2.num_terms <= 20:
            print(f"  Terms: {comm_H1_H2}")

    # [H1, H3] - commutator between even-odd hopping and on-site
    comm_H1_H3 = commutator(model.H1, model.H3)
    results['[H1, H3]'] = comm_H1_H3
    if verbose:
        print(f"\n[H1, H3] (hopping-interaction commutator):")
        print(f"  Number of terms: {comm_H1_H3.num_terms}")
        if comm_H1_H3.num_terms <= 20:
            print(f"  Terms: {comm_H1_H3}")

    # [H2, H3] - commutator between odd-even hopping and on-site
    comm_H2_H3 = commutator(model.H2, model.H3)
    results['[H2, H3]'] = comm_H2_H3
    if verbose:
        print(f"\n[H2, H3] (hopping-interaction commutator):")
        print(f"  Number of terms: {comm_H2_H3.num_terms}")
        if comm_H2_H3.num_terms <= 20:
            print(f"  Terms: {comm_H2_H3}")

    # [H_hop, H3] - total hopping with interaction
    comm_Hhop_H3 = commutator(model.H_hopping, model.H3)
    results['[H_hop, H3]'] = comm_Hhop_H3
    if verbose:
        print(f"\n[H_hopping, H3] (total hopping-interaction commutator):")
        print(f"  Number of terms: {comm_Hhop_H3.num_terms}")

    # Nested commutator [H1, [H2, H3]]
    nested_comm = commutator(model.H1, comm_H2_H3)
    results['[H1, [H2, H3]]'] = nested_comm
    if verbose:
        print(f"\n[H1, [H2, H3]] (nested commutator):")
        print(f"  Number of terms: {nested_comm.num_terms}")

    return results


def verify_equivalence(n: int, v: float = -1.0, u: float = 1.0, pbc: bool = False):
    """
    Verify that Pauli and fermionic representations give the same Hamiltonian.
    """
    print("=" * 70)
    print("Verification: Pauli vs Fermionic Representation")
    print(f"n = {n} sites, v = {v}, u = {u}, pbc = {pbc}")
    print("=" * 70)

    # Build both representations
    pauli_model = FermiHubbardPauli(n, v, u, pbc)
    fermionic_model = FermiHubbardFermionic(n, v, u, pbc)

    # Convert to matrices
    H_pauli = pauli_model.to_matrix()
    H_fermionic = fermionic_model.to_matrix()

    # Compare matrices
    diff = np.linalg.norm(H_pauli - H_fermionic)
    print(f"\nMatrix norm difference: {diff:.2e}")

    # Check Hermiticity
    print(f"Pauli Hermitian check: {np.allclose(H_pauli, H_pauli.conj().T)}")
    print(f"Fermionic Hermitian check: {np.allclose(H_fermionic, H_fermionic.conj().T)}")

    # Compare eigenvalues
    eigs_pauli = np.sort(np.linalg.eigvalsh(H_pauli))
    eigs_fermionic = np.sort(np.linalg.eigvalsh(H_fermionic))
    eig_diff = np.linalg.norm(eigs_pauli - eigs_fermionic)
    print(f"Eigenvalue difference: {eig_diff:.2e}")

    # Compare PauliSum representations
    pauli_sum_direct = pauli_model.H_total
    pauli_sum_from_of = fermionic_model.to_pauli_sum()

    print(f"\nDirect Pauli construction: {pauli_sum_direct.num_terms} terms")
    print(f"OpenFermion JW transform: {pauli_sum_from_of.num_terms} terms")

    # Check term-by-term agreement
    direct_terms = set(pauli_sum_direct.terms.keys())
    of_terms = set(pauli_sum_from_of.terms.keys())

    missing_in_direct = of_terms - direct_terms
    missing_in_of = direct_terms - of_terms

    if missing_in_direct:
        print(f"Terms in OpenFermion but not in direct: {len(missing_in_direct)}")
    if missing_in_of:
        print(f"Terms in direct but not in OpenFermion: {len(missing_in_of)}")

    # Compare coefficients of common terms
    common_terms = direct_terms & of_terms
    coeff_errors = []
    for ps in common_terms:
        c1 = pauli_sum_direct.terms[ps]
        c2 = pauli_sum_from_of.terms[ps]
        coeff_errors.append(abs(c1 - c2))

    if coeff_errors:
        max_coeff_err = max(coeff_errors)
        print(f"Max coefficient error in common terms: {max_coeff_err:.2e}")

    equivalence = diff < 1e-10 and eig_diff < 1e-10
    print(f"\n{'✓ VERIFIED: Representations are equivalent!' if equivalence else '✗ MISMATCH detected!'}")

    return equivalence, pauli_model, fermionic_model


def verify_commutator_matrix(model: FermiHubbardPauli, comm_name: str, comm_pauli: PauliSum):
    """
    Verify a commutator computed via Pauli algebra against matrix calculation.
    """
    # Build matrices for H1, H2, H3
    dim = 2 ** model.n_qubits

    I = np.array([[1, 0], [0, 1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    pauli_dict = {'I': I, 'X': X, 'Y': Y, 'Z': Z}

    def pauli_sum_to_matrix(psum: PauliSum) -> np.ndarray:
        H = np.zeros((dim, dim), dtype=complex)
        for ps, coeff in psum.terms.items():
            ops = [pauli_dict[ps.get(q)] for q in range(model.n_qubits)]
            term_matrix = reduce(np.kron, ops)
            H += coeff * term_matrix
        return H

    # Convert commutator PauliSum to matrix
    comm_matrix_pauli = pauli_sum_to_matrix(comm_pauli)

    # Compute commutator directly from matrices
    if '[H1, H2]' in comm_name:
        H1_mat = pauli_sum_to_matrix(model.H1)
        H2_mat = pauli_sum_to_matrix(model.H2)
        comm_matrix_direct = H1_mat @ H2_mat - H2_mat @ H1_mat
    elif '[H1, H3]' in comm_name:
        H1_mat = pauli_sum_to_matrix(model.H1)
        H3_mat = pauli_sum_to_matrix(model.H3)
        comm_matrix_direct = H1_mat @ H3_mat - H3_mat @ H1_mat
    elif '[H2, H3]' in comm_name:
        H2_mat = pauli_sum_to_matrix(model.H2)
        H3_mat = pauli_sum_to_matrix(model.H3)
        comm_matrix_direct = H2_mat @ H3_mat - H3_mat @ H2_mat
    else:
        return None

    # Compare
    diff = np.linalg.norm(comm_matrix_pauli - comm_matrix_direct)
    return diff


# =============================================================================
# Part 6: Main Execution
# =============================================================================

if __name__ == "__main__":
    # Parameters for n=4 site Fermi-Hubbard model
    n = 4
    v = -1.0  # Hopping
    u = 1.0   # On-site interaction
    pbc = False

    print("\n" + "=" * 70)
    print("1D Fermi-Hubbard Model: Pauli Operator Algebra Analysis")
    print("=" * 70)

    # Step 1: Verify equivalence between representations
    print("\n" + "-" * 70)
    print("STEP 1: Verify Pauli ↔ Fermionic Equivalence")
    print("-" * 70)
    equiv, pauli_model, fermionic_model = verify_equivalence(n, v, u, pbc)

    # Step 2: Analyze Hamiltonian structure
    print("\n" + "-" * 70)
    print("STEP 2: Hamiltonian Structure Analysis")
    print("-" * 70)
    print(f"\nH1 (even-odd hopping): {pauli_model.H1.num_terms} Pauli terms")
    print(f"H2 (odd-even hopping): {pauli_model.H2.num_terms} Pauli terms")
    print(f"H3 (on-site interaction): {pauli_model.H3.num_terms} Pauli terms")
    print(f"H_total: {pauli_model.H_total.num_terms} Pauli terms")

    print("\nSample hopping terms:")
    count = 0
    for ps, coeff in pauli_model.H1.terms.items():
        if count < 4:
            print(f"  {coeff:.4g} * {ps}  (weight={ps.weight})")
            count += 1

    print("\nSample on-site terms:")
    count = 0
    for ps, coeff in pauli_model.H3.terms.items():
        if count < 4:
            print(f"  {coeff:.4g} * {ps}  (weight={ps.weight})")
            count += 1

    # Step 3: Compute commutators using Pauli algebra
    print("\n" + "-" * 70)
    print("STEP 3: Commutator Analysis (Pauli Algebra)")
    print("-" * 70)
    comm_results = analyze_commutators(pauli_model, verbose=True)

    # Step 4: Verify commutators against matrix calculations
    print("\n" + "-" * 70)
    print("STEP 4: Verify Commutators (Pauli Algebra vs Matrix)")
    print("-" * 70)

    for comm_name in ['[H1, H2]', '[H1, H3]', '[H2, H3]']:
        comm_pauli = comm_results[comm_name]
        diff = verify_commutator_matrix(pauli_model, comm_name, comm_pauli)
        status = "✓" if diff < 1e-10 else "✗"
        print(f"{status} {comm_name}: matrix difference = {diff:.2e}")

    # Step 5: Commutator norm analysis (relevant for Trotter error)
    print("\n" + "-" * 70)
    print("STEP 5: Commutator Norms (Trotter Error Analysis)")
    print("-" * 70)

    dim = 2 ** pauli_model.n_qubits
    I = np.array([[1, 0], [0, 1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    pauli_dict = {'I': I, 'X': X, 'Y': Y, 'Z': Z}

    def pauli_sum_to_matrix(psum: PauliSum) -> np.ndarray:
        H = np.zeros((dim, dim), dtype=complex)
        for ps, coeff in psum.terms.items():
            ops = [pauli_dict[ps.get(q)] for q in range(pauli_model.n_qubits)]
            term_matrix = reduce(np.kron, ops)
            H += coeff * term_matrix
        return H

    for comm_name, comm_pauli in comm_results.items():
        comm_matrix = pauli_sum_to_matrix(comm_pauli)
        spectral_norm = np.linalg.norm(comm_matrix, ord=2)
        fro_norm = np.linalg.norm(comm_matrix, 'fro')
        print(f"{comm_name}:")
        print(f"  Spectral norm: {spectral_norm:.6f}")
        print(f"  Frobenius norm: {fro_norm:.6f}")
        print(f"  Number of Pauli terms: {comm_pauli.num_terms}")

    print("\n" + "=" * 70)
    print("Analysis Complete!")
    print("=" * 70)
