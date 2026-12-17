"""
2D Mixed Field Ising Model: Trotter Circuit Visualization and Gate Counting

This module creates and visualizes Trotter circuits (1st, 2nd, 4th order) for
the 2D Mixed Field Ising model, and counts the single-qubit Pauli rotations.

Model: H = h_x Σ X_j + h_z Σ Z_j + J Σ_{<i,j>} X_i X_j

Decomposition: H = A + B where
  A = h_x Σ X_j + J Σ_{<i,j>} X_i X_j  (X-type terms, all commute)
  B = h_z Σ Z_j                         (Z-type terms, all commute)

Trotter formulas:
- PF1: e^{-i A dt} e^{-i B dt}
- PF2: e^{-i A dt/2} e^{-i B dt} e^{-i A dt/2}
- PF4: Suzuki's 4th order with u = 1/(4-4^{1/3})

Author: Generated for Simulation-Advantage project
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RXXGate, RXGate, RZGate
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.compiler.transpiler import transpile
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class TrotterGateCounts:
    """Container for Trotter circuit gate counts."""
    order: int
    n_qubits: int
    Lx: int
    Ly: int
    pbc: bool

    # High-level counts (before decomposition)
    n_rxx_gates: int  # RXX gates
    n_rx_gates: int   # RX gates (single-qubit X rotations)
    n_rz_gates: int   # RZ gates (single-qubit Z rotations)

    # Decomposed counts (to CNOT + single-qubit)
    n_cnot: int
    n_single_qubit: int
    total_gates: int
    circuit_depth: int

    def summary(self) -> str:
        lines = [
            "=" * 60,
            f"Trotter Order {self.order} - {self.Lx}x{self.Ly} 2D Lattice ({self.n_qubits} qubits)",
            f"Boundary conditions: {'Periodic' if self.pbc else 'Open'}",
            "=" * 60,
            "",
            "High-level gate counts (one Trotter step):",
            f"  RXX (2-qubit) gates: {self.n_rxx_gates}",
            f"  RX (single-qubit) gates: {self.n_rx_gates}",
            f"  RZ (single-qubit) gates: {self.n_rz_gates}",
            f"  Total single-qubit rotations: {self.n_rx_gates + self.n_rz_gates}",
            "",
            "Decomposed to {CNOT, single-qubit} basis:",
            f"  CNOT gates: {self.n_cnot}",
            f"  Single-qubit gates: {self.n_single_qubit}",
            f"  Total gates: {self.total_gates}",
            f"  Circuit depth: {self.circuit_depth}",
            "=" * 60,
        ]
        return "\n".join(lines)


class MFI2DTrotterCircuit:
    """
    2D Mixed Field Ising model Trotter circuit builder.

    Hamiltonian:
        H = h_x Σ X_j + h_z Σ Z_j + J Σ_{<i,j>} X_i X_j

    For 2D lattice: nearest-neighbor XX interactions along both axes.
    """

    def __init__(self, Lx: int, Ly: int,
                 h_x: float = 1.0, h_z: float = 1.0, J: float = 1.0,
                 pbc: bool = False):
        """
        Initialize 2D MFI circuit builder.

        Args:
            Lx: X-dimension of the lattice
            Ly: Y-dimension of the lattice
            h_x: Transverse field strength (X field)
            h_z: Longitudinal field strength (Z field)
            J: Ising coupling strength
            pbc: Periodic boundary conditions
        """
        self.Lx = Lx
        self.Ly = Ly
        self.n_qubits = Lx * Ly
        self.h_x = h_x
        self.h_z = h_z
        self.J = J
        self.pbc = pbc

        # Precompute bonds
        self.horizontal_bonds = self._get_horizontal_bonds()
        self.vertical_bonds = self._get_vertical_bonds()
        self.all_bonds = self.horizontal_bonds + self.vertical_bonds

    def _site_to_qubit(self, x: int, y: int) -> int:
        """Convert 2D site coordinates to qubit index (row-major)."""
        return y * self.Lx + x

    def _qubit_to_site(self, q: int) -> Tuple[int, int]:
        """Convert qubit index to 2D site coordinates."""
        return q % self.Lx, q // self.Lx

    def _get_horizontal_bonds(self) -> List[Tuple[int, int]]:
        """Get all horizontal XX bonds (x, y) - (x+1, y)."""
        bonds = []
        for y in range(self.Ly):
            for x in range(self.Lx - 1):
                q1 = self._site_to_qubit(x, y)
                q2 = self._site_to_qubit(x + 1, y)
                bonds.append((q1, q2))
            # Periodic horizontal bond
            if self.pbc and self.Lx > 2:
                q1 = self._site_to_qubit(self.Lx - 1, y)
                q2 = self._site_to_qubit(0, y)
                bonds.append((q1, q2))
        return bonds

    def _get_vertical_bonds(self) -> List[Tuple[int, int]]:
        """Get all vertical XX bonds (x, y) - (x, y+1)."""
        bonds = []
        for y in range(self.Ly - 1):
            for x in range(self.Lx):
                q1 = self._site_to_qubit(x, y)
                q2 = self._site_to_qubit(x, y + 1)
                bonds.append((q1, q2))
        # Periodic vertical bonds
        if self.pbc and self.Ly > 2:
            for x in range(self.Lx):
                q1 = self._site_to_qubit(x, self.Ly - 1)
                q2 = self._site_to_qubit(x, 0)
                bonds.append((q1, q2))
        return bonds

    def _apply_U_X(self, qc: QuantumCircuit, coeff: float, dt: float) -> QuantumCircuit:
        """
        Apply U_X(coeff * dt) = exp(-i * coeff * dt * (J * XX + h_x * X))

        All X-type terms commute, so we can apply them in any order.
        """
        theta_xx = 2 * coeff * dt * self.J
        theta_x = 2 * coeff * dt * self.h_x

        # Apply XX gates on all bonds
        for (q1, q2) in self.all_bonds:
            qc.append(RXXGate(theta_xx), [q1, q2])

        # Apply single-qubit X rotations on all qubits
        for q in range(self.n_qubits):
            qc.append(RXGate(theta_x), [q])

        return qc

    def _apply_U_Z(self, qc: QuantumCircuit, coeff: float, dt: float) -> QuantumCircuit:
        """
        Apply U_Z(coeff * dt) = exp(-i * coeff * dt * h_z * Z)

        All Z terms commute, so we can apply them in any order.
        """
        theta_z = 2 * coeff * dt * self.h_z

        # Apply single-qubit Z rotations on all qubits
        for q in range(self.n_qubits):
            qc.append(RZGate(theta_z), [q])

        return qc

    def build_pf1_circuit(self, dt: float = 1.0) -> QuantumCircuit:
        """
        Build first-order Trotter (Lie-Trotter) circuit.

        PF1 = e^{-i A dt} e^{-i B dt}
            = U_X(dt) * U_Z(dt)
        """
        qc = QuantumCircuit(self.n_qubits)
        qc = self._apply_U_X(qc, 1.0, dt)
        qc = self._apply_U_Z(qc, 1.0, dt)
        return qc

    def build_pf2_circuit(self, dt: float = 1.0) -> QuantumCircuit:
        """
        Build second-order Trotter (Strang splitting) circuit.

        PF2 = e^{-i A dt/2} e^{-i B dt} e^{-i A dt/2}
            = U_X(dt/2) * U_Z(dt) * U_X(dt/2)
        """
        qc = QuantumCircuit(self.n_qubits)
        qc = self._apply_U_X(qc, 0.5, dt)
        qc = self._apply_U_Z(qc, 1.0, dt)
        qc = self._apply_U_X(qc, 0.5, dt)
        return qc

    def build_pf4_circuit(self, dt: float = 1.0) -> QuantumCircuit:
        """
        Build fourth-order Suzuki-Trotter circuit.

        PF4 = [PF2(u*dt)]^2 * PF2((1-4u)*dt) * [PF2(u*dt)]^2
        where u = 1/(4 - 4^{1/3}) ≈ 0.4145

        Optimized form (merged rotations):
        U_Z(u*dt) U_X(u*dt) U_Z(u*dt)
        U_X((1-3u)*dt/2) U_Z((1-4u)*dt) U_X((1-3u)*dt/2)
        U_Z(u*dt) U_X(u*dt) U_Z(u*dt) U_X(u*dt)
        """
        u = 1.0 / (4.0 - 4.0 ** (1.0/3.0))  # ≈ 0.4145

        qc = QuantumCircuit(self.n_qubits)

        # First block
        qc = self._apply_U_Z(qc, u, dt)
        qc = self._apply_U_X(qc, u, dt)
        qc = self._apply_U_Z(qc, u, dt)

        # Middle block
        qc = self._apply_U_X(qc, (1 - 3*u)/2, dt)
        qc = self._apply_U_Z(qc, 1 - 4*u, dt)
        qc = self._apply_U_X(qc, (1 - 3*u)/2, dt)

        # Last block
        qc = self._apply_U_Z(qc, u, dt)
        qc = self._apply_U_X(qc, u, dt)
        qc = self._apply_U_Z(qc, u, dt)
        qc = self._apply_U_X(qc, u, dt)

        return qc

    def count_gates(self, order: int, dt: float = 1.0) -> TrotterGateCounts:
        """
        Count gates for a Trotter circuit of given order.

        Args:
            order: Trotter order (1, 2, or 4)
            dt: Time step

        Returns:
            TrotterGateCounts with detailed gate statistics
        """
        if order == 1:
            qc = self.build_pf1_circuit(dt)
        elif order == 2:
            qc = self.build_pf2_circuit(dt)
        elif order == 4:
            qc = self.build_pf4_circuit(dt)
        else:
            raise ValueError(f"Unsupported order: {order}")

        # Count high-level gates
        ops = qc.count_ops()
        n_rxx = ops.get('rxx', 0)
        n_rx = ops.get('rx', 0)
        n_rz = ops.get('rz', 0)

        # Decompose to CNOT + single-qubit basis
        qc_decomposed = transpile(qc, basis_gates=['cx', 'rx', 'ry', 'rz', 'h'],
                                   optimization_level=0)
        ops_decomposed = qc_decomposed.count_ops()

        n_cnot = ops_decomposed.get('cx', 0)
        n_single = sum(ops_decomposed.get(g, 0) for g in ['rx', 'ry', 'rz', 'h'])

        return TrotterGateCounts(
            order=order,
            n_qubits=self.n_qubits,
            Lx=self.Lx,
            Ly=self.Ly,
            pbc=self.pbc,
            n_rxx_gates=n_rxx,
            n_rx_gates=n_rx,
            n_rz_gates=n_rz,
            n_cnot=n_cnot,
            n_single_qubit=n_single,
            total_gates=n_cnot + n_single,
            circuit_depth=qc_decomposed.depth()
        )

    def get_hamiltonian_as_sparse_pauli(self) -> SparsePauliOp:
        """Return the Hamiltonian as a Qiskit SparsePauliOp."""
        terms = []

        # XX terms
        for (q1, q2) in self.all_bonds:
            pauli_str = ['I'] * self.n_qubits
            pauli_str[q1] = 'X'
            pauli_str[q2] = 'X'
            terms.append((''.join(reversed(pauli_str)), self.J))

        # Single-qubit X terms
        for q in range(self.n_qubits):
            pauli_str = ['I'] * self.n_qubits
            pauli_str[q] = 'X'
            terms.append((''.join(reversed(pauli_str)), self.h_x))

        # Single-qubit Z terms
        for q in range(self.n_qubits):
            pauli_str = ['I'] * self.n_qubits
            pauli_str[q] = 'Z'
            terms.append((''.join(reversed(pauli_str)), self.h_z))

        return SparsePauliOp.from_list(terms)


def print_lattice_diagram(Lx: int, Ly: int, pbc: bool = False):
    """Print ASCII diagram of the 2D lattice with qubit numbering."""
    print(f"\n{'='*40}")
    print(f"2D Lattice Layout ({Lx}x{Ly}, {'PBC' if pbc else 'OBC'})")
    print(f"{'='*40}")
    print("Qubit numbering (row-major):\n")

    for y in range(Ly):
        # Print qubit row
        row = ""
        for x in range(Lx):
            q = y * Lx + x
            row += f"({q:2d})"
            if x < Lx - 1:
                row += "---"
            elif pbc and Lx > 1:
                row += "~~~"  # Periodic bond
        print(row)

        # Print vertical bonds
        if y < Ly - 1:
            bond_row = ""
            for x in range(Lx):
                bond_row += " |  "
                if x < Lx - 1:
                    bond_row += "   "
            print(bond_row)
        elif pbc and Ly > 1:
            bond_row = ""
            for x in range(Lx):
                bond_row += " ~  "  # Periodic bond
                if x < Lx - 1:
                    bond_row += "   "
            print(bond_row)
    print()


def analyze_gate_scaling():
    """Analyze how gate counts scale with lattice size."""
    print("\n" + "=" * 70)
    print("Gate Count Scaling Analysis for 2D MFI Trotter Circuits")
    print("=" * 70)

    # Header
    print(f"\n{'Lattice':>8} {'Qubits':>6} {'Bonds':>6} | "
          f"{'PF1':>12} {'PF2':>12} {'PF4':>12} | "
          f"{'PF1(1q)':>8} {'PF2(1q)':>8} {'PF4(1q)':>8}")
    print("-" * 100)

    lattices = [(2, 2), (2, 3), (3, 3), (3, 4), (4, 4)]

    for Lx, Ly in lattices:
        builder = MFI2DTrotterCircuit(Lx, Ly, pbc=False)
        n_bonds = len(builder.all_bonds)

        counts = {}
        for order in [1, 2, 4]:
            counts[order] = builder.count_gates(order)

        print(f"{Lx}x{Ly:>4} {builder.n_qubits:>6} {n_bonds:>6} | "
              f"{counts[1].n_rxx_gates:>12} {counts[2].n_rxx_gates:>12} {counts[4].n_rxx_gates:>12} | "
              f"{counts[1].n_rx_gates + counts[1].n_rz_gates:>8} "
              f"{counts[2].n_rx_gates + counts[2].n_rz_gates:>8} "
              f"{counts[4].n_rx_gates + counts[4].n_rz_gates:>8}")

    print("\nNote: 'RXX' = 2-qubit RXX gates, '1q' = total single-qubit rotations (RX + RZ)")


def main():
    """Demonstrate 2D MFI Trotter circuit visualization and gate counting."""

    print("=" * 70)
    print("2D Mixed Field Ising Model: Trotter Circuit Analysis")
    print("H = h_x Σ X_j + h_z Σ Z_j + J Σ_{<i,j>} X_i X_j")
    print("=" * 70)

    # Small 2x2 lattice example
    Lx, Ly = 2, 2
    pbc = False

    print_lattice_diagram(Lx, Ly, pbc)

    builder = MFI2DTrotterCircuit(Lx, Ly, h_x=1.0, h_z=0.5, J=1.0, pbc=pbc)

    print(f"Number of horizontal bonds: {len(builder.horizontal_bonds)}")
    print(f"Horizontal bonds: {builder.horizontal_bonds}")
    print(f"Number of vertical bonds: {len(builder.vertical_bonds)}")
    print(f"Vertical bonds: {builder.vertical_bonds}")
    print(f"Total bonds: {len(builder.all_bonds)}")

    # Build and analyze circuits for all orders
    for order in [1, 2, 4]:
        print(f"\n{'='*60}")
        print(f"Order {order} Trotter Circuit")
        print(f"{'='*60}")

        counts = builder.count_gates(order)
        print(counts.summary())

        # Build circuit for visualization
        if order == 1:
            qc = builder.build_pf1_circuit()
        elif order == 2:
            qc = builder.build_pf2_circuit()
        else:
            qc = builder.build_pf4_circuit()

        print(f"\nCircuit (high-level view):")
        print(qc.draw(output='text', fold=120))

    # 3x3 lattice
    print("\n" + "=" * 70)
    print("3x3 Lattice Analysis (9 qubits)")
    print("=" * 70)

    Lx, Ly = 3, 3
    print_lattice_diagram(Lx, Ly, pbc=False)

    builder_3x3 = MFI2DTrotterCircuit(Lx, Ly, h_x=1.0, h_z=0.5, J=1.0, pbc=False)

    for order in [1, 2, 4]:
        counts = builder_3x3.count_gates(order)
        print(counts.summary())

    # Scaling analysis
    analyze_gate_scaling()

    # Formulas summary
    print("\n" + "=" * 70)
    print("Gate Count Formulas for 2D MFI (Lx × Ly lattice, OBC)")
    print("=" * 70)
    print("""
For an Lx × Ly lattice with open boundary conditions:
  - Number of qubits: n = Lx × Ly
  - Number of horizontal bonds: (Lx - 1) × Ly
  - Number of vertical bonds: Lx × (Ly - 1)
  - Total bonds: B = (Lx - 1) × Ly + Lx × (Ly - 1) = 2×Lx×Ly - Lx - Ly

One-step Trotter gate counts (high-level):
  - PF1: B RXX gates + n RX gates + n RZ gates
       = 1×B RXX + 1×n RX + 1×n RZ

  - PF2: 2×B RXX gates + 2×n RX gates + 1×n RZ gates
       (two U_X layers, one U_Z layer)

  - PF4: 10×B RXX gates + 10×n RX gates + 5×n RZ gates
       (optimized: 5 U_X layers, 5 U_Z layers merged)

Each RXX decomposes to 2 CNOTs + rotations.
""")


if __name__ == "__main__":
    main()
