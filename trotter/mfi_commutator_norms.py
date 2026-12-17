"""
Mixed Field Ising Model: Trotter Commutator Norm Evaluation

This module evaluates commutator norms for first-order, second-order, and
fourth-order Trotter formulas applied to the 1D and 2D Mixed Field Ising model.

Model: H = h_x Σ X_j + h_z Σ Z_j + J Σ X_j X_{j+1}

Decomposition: H = A + B where
  A = h_x Σ X_j + J Σ X_j X_{j+1}  (X-type terms, all commute)
  B = h_z Σ Z_j                     (Z-type terms, all commute)

Supports two analysis modes:
- Worst-case: Spectral norm (exact for small systems) or Pauli 1-norm (upper bound)
- Average-case: Normalized Schatten 2-norm (computed from Pauli coefficients)

Fourth-order Trotter uses the formula from Childs et al. (arXiv:1912.08854)
Proposition J.1 for two-term Hamiltonians.

Author: Generated for Simulation-Advantage project
"""

import numpy as np
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Tuple
from functools import reduce
import warnings

# Import Pauli algebra from existing module
from fermi_hubbard_pauli_commutator import (
    PauliString, PauliSum,
    commutator, pauli_one_norm, normalized_schatten_2_norm
)


# =============================================================================
# Fourth-Order Trotter Coefficients (Childs et al., arXiv:1912.08854, Prop J.1)
# =============================================================================

# 8 coefficients for two-term Hamiltonians H = A + B
# Error bound: ||S_4(t) - e^{-itH}|| <= t^5 * sum c * ||[...[...[...]]...||
FOURTH_ORDER_COEFFS_2TERM = {
    ('A', 'A', 'A', 'B', 'A'): 0.0047,
    ('A', 'A', 'B', 'B', 'A'): 0.0057,
    ('A', 'B', 'A', 'B', 'A'): 0.0046,
    ('A', 'B', 'B', 'B', 'A'): 0.0074,
    ('B', 'A', 'A', 'B', 'A'): 0.0097,
    ('B', 'A', 'B', 'B', 'A'): 0.0097,
    ('B', 'B', 'A', 'B', 'A'): 0.0173,
    ('B', 'B', 'B', 'B', 'A'): 0.0284,
}


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class TrotterCommutatorNorms:
    """
    Results container for Trotter commutator norm analysis.

    Attributes:
        order: Trotter order (1, 2, or 4)
        n_qubits: Number of qubits
        model_params: Dictionary of model parameters
        commutator_norms: Dictionary mapping commutator names to their norms
        error_bound_spectral: Aggregated worst-case bound using spectral norm
        error_bound_one_norm: Aggregated worst-case bound using Pauli 1-norm
        error_bound_schatten2: Aggregated average-case bound using Schatten-2 norm
    """
    order: int
    n_qubits: int
    model_params: Dict[str, float] = field(default_factory=dict)
    commutator_norms: Dict[str, Dict[str, float]] = field(default_factory=dict)
    error_bound_spectral: Optional[float] = None
    error_bound_one_norm: float = 0.0
    error_bound_schatten2: float = 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    def summary(self) -> str:
        """Return formatted summary string."""
        lines = [
            "=" * 70,
            f"Trotter Order: {self.order}",
            f"System: {self.n_qubits} qubits (Mixed Field Ising)",
            f"Parameters: {self.model_params}",
            "=" * 70,
            "",
            "Individual Commutator Norms:",
        ]

        for name, norms in self.commutator_norms.items():
            norm_parts = []
            if 'spectral' in norms:
                norm_parts.append(f"spectral={norms['spectral']:.6f}")
            norm_parts.append(f"1-norm={norms['one_norm']:.6f}")
            norm_parts.append(f"S2-norm={norms['schatten2']:.6f}")
            lines.append(f"  {name}: {', '.join(norm_parts)}")

        lines.extend([
            "",
            "Aggregated Error Bounds (coefficients for t^p/r^(p-1) scaling):",
            f"  Worst-case (1-norm upper bound): {self.error_bound_one_norm:.6f}",
            f"  Average-case (Schatten-2 norm):  {self.error_bound_schatten2:.6f}",
        ])

        if self.error_bound_spectral is not None:
            lines.append(f"  Worst-case (exact spectral norm): {self.error_bound_spectral:.6f}")

        lines.append("=" * 70)
        return "\n".join(lines)


# =============================================================================
# Mixed Field Ising Model
# =============================================================================

class MixedFieldIsingPauli:
    """
    1D or 2D Mixed Field Ising model in Pauli representation.

    Hamiltonian:
        H = h_x Σ X_j + h_z Σ Z_j + J Σ X_j X_{j+1}

    Decomposition:
        A = h_x Σ X_j + J Σ X_j X_{j+1}  (X-type terms)
        B = h_z Σ Z_j                     (Z-type terms)

    For 2D: nearest-neighbor XX interactions along both axes.
    """

    def __init__(self, n_qubits: int, h_x: float = 1.0, h_z: float = 1.0,
                 J: float = 1.0, pbc: bool = False, dim: int = 1,
                 Lx: Optional[int] = None, Ly: Optional[int] = None):
        """
        Initialize Mixed Field Ising model.

        Args:
            n_qubits: Total number of qubits
            h_x: Transverse field strength (X field)
            h_z: Longitudinal field strength (Z field)
            J: Ising coupling strength
            pbc: Periodic boundary conditions
            dim: Dimension (1 or 2)
            Lx: X-dimension size (for 2D, defaults to sqrt(n_qubits))
            Ly: Y-dimension size (for 2D, defaults to sqrt(n_qubits))
        """
        self.n_qubits = n_qubits
        self.h_x = h_x
        self.h_z = h_z
        self.J = J
        self.pbc = pbc
        self.dim = dim

        # Set up lattice dimensions
        if dim == 1:
            self.Lx = n_qubits
            self.Ly = 1
        else:  # dim == 2
            if Lx is not None and Ly is not None:
                assert Lx * Ly == n_qubits, f"Lx*Ly={Lx*Ly} != n_qubits={n_qubits}"
                self.Lx = Lx
                self.Ly = Ly
            else:
                # Assume square lattice
                L = int(np.sqrt(n_qubits))
                assert L * L == n_qubits, f"n_qubits={n_qubits} is not a perfect square"
                self.Lx = L
                self.Ly = L

        # Build Hamiltonian parts
        self.A = self._build_A()
        self.B = self._build_B()
        self.H_total = self.A + self.B

    def _site_to_qubit(self, x: int, y: int = 0) -> int:
        """Convert 2D site coordinates to qubit index."""
        return y * self.Lx + x

    def _build_A(self) -> PauliSum:
        """
        Build A = h_x Σ X_j + J Σ X_j X_{j+1} (X-type terms).
        """
        A = PauliSum()

        # Single-site X terms: h_x * Σ X_j
        for q in range(self.n_qubits):
            ps = PauliString.from_dict({q: 'X'})
            A = A + PauliSum.from_pauli_string(ps, self.h_x)

        # XX interaction terms
        if self.dim == 1:
            # 1D: X_j X_{j+1}
            n_bonds = self.n_qubits if self.pbc else self.n_qubits - 1
            for j in range(n_bonds):
                q1 = j
                q2 = (j + 1) % self.n_qubits
                ps = PauliString.from_dict({q1: 'X', q2: 'X'})
                A = A + PauliSum.from_pauli_string(ps, self.J)
        else:
            # 2D: horizontal and vertical bonds
            for y in range(self.Ly):
                for x in range(self.Lx):
                    q1 = self._site_to_qubit(x, y)

                    # Horizontal bond (x, y) - (x+1, y)
                    if x < self.Lx - 1 or self.pbc:
                        x2 = (x + 1) % self.Lx
                        q2 = self._site_to_qubit(x2, y)
                        ps = PauliString.from_dict({q1: 'X', q2: 'X'})
                        A = A + PauliSum.from_pauli_string(ps, self.J)

                    # Vertical bond (x, y) - (x, y+1)
                    if y < self.Ly - 1 or self.pbc:
                        y2 = (y + 1) % self.Ly
                        q2 = self._site_to_qubit(x, y2)
                        ps = PauliString.from_dict({q1: 'X', q2: 'X'})
                        A = A + PauliSum.from_pauli_string(ps, self.J)

        return A.simplify()

    def _build_B(self) -> PauliSum:
        """
        Build B = h_z Σ Z_j (Z-type terms).
        """
        B = PauliSum()

        for q in range(self.n_qubits):
            ps = PauliString.from_dict({q: 'Z'})
            B = B + PauliSum.from_pauli_string(ps, self.h_z)

        return B.simplify()


# =============================================================================
# Main Evaluator Class
# =============================================================================

class MFITrotterNormEvaluator:
    """
    Evaluates commutator norms for Trotter formulas applied to MFI model.

    Supports:
    - First-order (p=1): [A, B]
    - Second-order (p=2): [B,[B,A]] and [A,[A,B]]
    - Fourth-order (p=4): 8 nested commutators using Childs et al. Prop J.1

    For small systems (n <= 10 qubits): Uses matrix representation for exact spectral norms
    For large systems (n > 10 qubits): Uses Pauli coefficient representation for scalability
    """

    SMALL_SYSTEM_THRESHOLD = 10  # qubits

    def __init__(self, n_qubits: int, h_x: float = 1.0, h_z: float = 1.0,
                 J: float = 1.0, pbc: bool = False, dim: int = 1,
                 Lx: Optional[int] = None, Ly: Optional[int] = None,
                 use_matrix: Optional[bool] = None):
        """
        Initialize evaluator with MFI model parameters.

        Args:
            n_qubits: Number of qubits
            h_x: Transverse field strength
            h_z: Longitudinal field strength
            J: Ising coupling strength
            pbc: Periodic boundary conditions
            dim: Dimension (1 or 2)
            Lx, Ly: Lattice dimensions for 2D
            use_matrix: Force matrix (True) or Pauli (False) representation
        """
        self.n_qubits = n_qubits
        self.h_x = h_x
        self.h_z = h_z
        self.J = J
        self.pbc = pbc
        self.dim = dim

        # Auto-select representation
        if use_matrix is None:
            self.use_matrix = (n_qubits <= self.SMALL_SYSTEM_THRESHOLD)
        else:
            self.use_matrix = use_matrix

        # Build model
        self.model = MixedFieldIsingPauli(n_qubits, h_x, h_z, J, pbc, dim, Lx, Ly)

        # Model parameters for output
        self.model_params = {
            'h_x': h_x, 'h_z': h_z, 'J': J,
            'dim': dim, 'pbc': pbc
        }
        if dim == 2:
            self.model_params['Lx'] = self.model.Lx
            self.model_params['Ly'] = self.model.Ly

    def _pauli_sum_to_matrix(self, psum: PauliSum) -> np.ndarray:
        """Convert PauliSum to dense matrix representation."""
        dim = 2 ** self.n_qubits
        H_matrix = np.zeros((dim, dim), dtype=complex)

        # Pauli matrices
        I = np.array([[1, 0], [0, 1]], dtype=complex)
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        pauli_dict = {'I': I, 'X': X, 'Y': Y, 'Z': Z}

        for ps, coeff in psum.terms.items():
            ops = [pauli_dict[ps.get(q)] for q in range(self.n_qubits)]
            term_matrix = reduce(np.kron, ops)
            H_matrix += coeff * term_matrix

        return H_matrix

    def _compute_norms(self, psum: PauliSum) -> Dict[str, float]:
        """Compute all relevant norms for a PauliSum."""
        result = {
            'one_norm': pauli_one_norm(psum),
            'schatten2': normalized_schatten_2_norm(psum),
        }

        if self.use_matrix:
            try:
                mat = self._pauli_sum_to_matrix(psum)
                result['spectral'] = np.linalg.norm(mat, ord=2)
            except MemoryError:
                warnings.warn(f"Memory error computing spectral norm for {self.n_qubits} qubits")

        return result

    def evaluate_first_order(self) -> TrotterCommutatorNorms:
        """
        Evaluate commutator norms for first-order Trotter (S1).

        Error bound: ||S_1(t) - e^{-itH}|| <= (t^2/2) ||[B, A]||

        Returns:
            TrotterCommutatorNorms with first-order analysis results
        """
        # Compute [A, B] = [B, A] (just sign difference)
        comm_AB = commutator(self.model.A, self.model.B)

        commutator_norms = {
            '[A, B]': self._compute_norms(comm_AB)
        }

        # Error coefficient is (1/2) * ||[B, A]|| = (1/2) * ||[A, B]||
        norms = commutator_norms['[A, B]']

        return TrotterCommutatorNorms(
            order=1,
            n_qubits=self.n_qubits,
            model_params=self.model_params,
            commutator_norms=commutator_norms,
            error_bound_spectral=norms.get('spectral'),
            error_bound_one_norm=norms['one_norm'],
            error_bound_schatten2=norms['schatten2']
        )

    def evaluate_second_order(self) -> TrotterCommutatorNorms:
        """
        Evaluate commutator norms for second-order Trotter (S2).

        Error bound: ||S_2(t) - e^{-itH}|| <= (t^3/12)||[B,[B,A]]|| + (t^3/24)||[A,[A,B]]||

        Returns:
            TrotterCommutatorNorms with second-order analysis results
        """
        A, B = self.model.A, self.model.B

        # [B, [B, A]]
        inner_BA = commutator(B, A)
        comm_BBA = commutator(B, inner_BA)

        # [A, [A, B]]
        inner_AB = commutator(A, B)
        comm_AAB = commutator(A, inner_AB)

        commutator_norms = {
            '[B, [B, A]]': self._compute_norms(comm_BBA),
            '[A, [A, B]]': self._compute_norms(comm_AAB),
        }

        # Aggregate with coefficients: (1/12) * ||[B,[B,A]]|| + (1/24) * ||[A,[A,B]]||
        c1_norms = commutator_norms['[B, [B, A]]']
        c2_norms = commutator_norms['[A, [A, B]]']

        total_one_norm = (1/12) * c1_norms['one_norm'] + (1/24) * c2_norms['one_norm']
        total_schatten2 = (1/12) * c1_norms['schatten2'] + (1/24) * c2_norms['schatten2']

        total_spectral = None
        if 'spectral' in c1_norms and 'spectral' in c2_norms:
            total_spectral = (1/12) * c1_norms['spectral'] + (1/24) * c2_norms['spectral']

        return TrotterCommutatorNorms(
            order=2,
            n_qubits=self.n_qubits,
            model_params=self.model_params,
            commutator_norms=commutator_norms,
            error_bound_spectral=total_spectral,
            error_bound_one_norm=total_one_norm,
            error_bound_schatten2=total_schatten2
        )

    def evaluate_fourth_order(self) -> TrotterCommutatorNorms:
        """
        Evaluate commutator norms for fourth-order Trotter (S4).

        Uses Childs et al. Prop J.1 formula for two-term Hamiltonians:
        ||S_4(t) - e^{-itH}|| <= t^5 * Σ c_{ijklm} ||[H_i,[H_j,[H_k,[H_l,H_m]]]]||

        8 nested commutators with coefficients from Table in Prop J.1.

        Returns:
            TrotterCommutatorNorms with fourth-order analysis results
        """
        H_map = {'A': self.model.A, 'B': self.model.B}

        commutator_norms = {}
        total_one_norm = 0.0
        total_schatten2 = 0.0
        total_spectral = 0.0 if self.use_matrix else None

        for (i, j, k, l, m), coeff in FOURTH_ORDER_COEFFS_2TERM.items():
            # Compute nested commutator [H_i, [H_j, [H_k, [H_l, H_m]]]]
            # Start from innermost: [H_l, H_m]
            comm = commutator(H_map[l], H_map[m])
            comm = commutator(H_map[k], comm)
            comm = commutator(H_map[j], comm)
            comm = commutator(H_map[i], comm)

            name = f'[{i}, [{j}, [{k}, [{l}, {m}]]]]'
            norms = self._compute_norms(comm)
            commutator_norms[name] = norms

            # Aggregate with coefficient
            total_one_norm += coeff * norms['one_norm']
            total_schatten2 += coeff * norms['schatten2']
            if total_spectral is not None and 'spectral' in norms:
                total_spectral += coeff * norms['spectral']

        return TrotterCommutatorNorms(
            order=4,
            n_qubits=self.n_qubits,
            model_params=self.model_params,
            commutator_norms=commutator_norms,
            error_bound_spectral=total_spectral if self.use_matrix else None,
            error_bound_one_norm=total_one_norm,
            error_bound_schatten2=total_schatten2
        )

    def compute_error_bound(self, order: int, t: float, r: int,
                            norm_type: str = 'one_norm') -> float:
        """
        Compute actual Trotter error bound for given time and steps.

        Args:
            order: Trotter order (1, 2, or 4)
            t: Total evolution time
            r: Number of Trotter steps
            norm_type: 'one_norm', 'schatten2', or 'spectral'

        Returns:
            Error bound ||S_p(t/r)^r - e^{-itH}||
        """
        if order == 1:
            result = self.evaluate_first_order()
            # Error scales as t^2 / r
            coeff = getattr(result, f'error_bound_{norm_type}')
            return (t**2 / (2 * r)) * coeff
        elif order == 2:
            result = self.evaluate_second_order()
            # Error scales as t^3 / r^2
            coeff = getattr(result, f'error_bound_{norm_type}')
            return (t**3 / r**2) * coeff
        elif order == 4:
            result = self.evaluate_fourth_order()
            # Error scales as t^5 / r^4
            coeff = getattr(result, f'error_bound_{norm_type}')
            return (t**5 / r**4) * coeff
        else:
            raise ValueError(f"Unsupported order: {order}")


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    """Demonstrate MFI Trotter commutator norm evaluation."""

    print("=" * 70)
    print("Mixed Field Ising Model: Trotter Commutator Norm Evaluation")
    print("=" * 70)

    # 1D Example
    print("\n" + "=" * 70)
    print("1D MFI Model (N=8 qubits, OBC)")
    print("=" * 70)

    evaluator_1d = MFITrotterNormEvaluator(
        n_qubits=8, h_x=1.0, h_z=0.5, J=1.0, dim=1, pbc=False
    )

    r1 = evaluator_1d.evaluate_first_order()
    print(r1.summary())

    r2 = evaluator_1d.evaluate_second_order()
    print(r2.summary())

    r4 = evaluator_1d.evaluate_fourth_order()
    print(r4.summary())

    # Error bounds for specific t and r
    print("\nError bounds for t=1.0, r=10:")
    for order in [1, 2, 4]:
        err_1norm = evaluator_1d.compute_error_bound(order, t=1.0, r=10, norm_type='one_norm')
        err_s2 = evaluator_1d.compute_error_bound(order, t=1.0, r=10, norm_type='schatten2')
        print(f"  Order {order}: 1-norm={err_1norm:.6e}, S2-norm={err_s2:.6e}")

    # 2D Example
    print("\n" + "=" * 70)
    print("2D MFI Model (4x4 lattice = 16 qubits, OBC)")
    print("=" * 70)

    evaluator_2d = MFITrotterNormEvaluator(
        n_qubits=16, h_x=1.0, h_z=0.5, J=1.0, dim=2, Lx=4, Ly=4, pbc=False,
        use_matrix=False  # Too large for matrix representation
    )

    r1_2d = evaluator_2d.evaluate_first_order()
    print(r1_2d.summary())

    r2_2d = evaluator_2d.evaluate_second_order()
    print(r2_2d.summary())

    # Scaling analysis
    print("\n" + "=" * 70)
    print("Scaling Analysis: Error Coefficient vs System Size (1D)")
    print("=" * 70)
    print(f"{'N':>4} {'1st-order':>12} {'2nd-order':>12} {'4th-order':>12}")
    print("-" * 44)

    for n in [4, 6, 8, 10, 12]:
        ev = MFITrotterNormEvaluator(n_qubits=n, h_x=1.0, h_z=0.5, J=1.0, dim=1)
        e1 = ev.evaluate_first_order().error_bound_one_norm
        e2 = ev.evaluate_second_order().error_bound_one_norm
        e4 = ev.evaluate_fourth_order().error_bound_one_norm
        print(f"{n:>4} {e1:>12.4f} {e2:>12.6f} {e4:>12.6f}")


if __name__ == "__main__":
    main()
