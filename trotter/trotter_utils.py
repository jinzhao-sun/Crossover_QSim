import numpy as np
from qiskit.quantum_info import SparsePauliOp


# bounds 
def tight_bound(h_list: list, order: int, t: float, r: int, type='spectral', verbose=False):
    L = len(h_list)
    if isinstance(h_list[0], np.ndarray):
        d = h_list[0].shape[0]
    elif isinstance(h_list[0], SparsePauliOp):
        n = h_list[0].num_qubits
        d = 2**n
    # elif isinstance(h_list[0], csr_matrix):
    #     d = h_list[0].todense().shape[0]
    else:
        raise ValueError('Hamiltonian type is not defined')

    if order == 1:
        a_comm = 0
        for i in range(0, L-1):
            # if isinstance(h_list[i], np.ndarray):
            #     temp = np.zeros((d, d), dtype=complex)
            # else:
            #     temp = SparsePauliOp.from_list([("I"*n, 0)])
            
            # for j in range(i + 1, L):
            #     temp += commutator(h_list[i], h_list[j])
            temp = sum([commutator(h_list[i], h_list[j]) for j in range(i + 1, L)])
            a_comm += norm(temp, ord=type)

        if type == 'spectral':
            error = a_comm * t**2 / (2*r)
        elif type == 'fro':
            error = a_comm * t**2 / (2*r*np.sqrt(d))
        else:
            raise ValueError(f'type={type} is not defined')
    elif order == 2:
        c1 = 0
        c2 = 0
        for i in range(0, L-1):
            # if isinstance(h_list[i], np.ndarray):
            #     temp = np.zeros((d, d), dtype=complex)
            # else:
            #     temp = SparsePauliOp.from_list([("I"*n, 0)])
            # for j in range(i + 1, L):
            #     temp += h_list[j]
            temp = sum(h_list[i+1:])
            # h_sum3 = sum(h[k] for k in range(i+1, L))
            # print(h_sum3.shape)
            # h_sum2 = sum(h[k] for k in range(i+1, L))
            c1 += norm(commutator(temp, commutator(temp, h_list[i])), ord=type) 
            # c1 = norm(commutator(h[0]+h[1], commutator(h[1]+h[2], h[0]))) + norm(commutator(h[2], commutator(h[2], h[1])))
            # c2 = norm(commutator(h[0], commutator(h[0],h[1]+h[2]))) + norm(commutator(h[1], commutator(h[1], h[2])))
            c2 += norm(commutator(h_list[i], commutator(h_list[i], temp)), ord=type)
        if type == 'spectral':
            error = c1 * t**3 / r**2 / 12 + c2 *  t**3 / r**2 / 24 
        elif type == 'fro':
            # print(c1, c2)
            error = c1 * t**3 / r**2 / 12 / np.sqrt(d) + c2 *  t**3 / r**2 / 24 / np.sqrt(d)
            # print('random input:', error)
        elif type == '4':
            error = c1 * t**3 / r**2 / 12 / d**(1/4) + c2 *  t**3 / r**2 / 24 / d**(1/4)
        else:
            raise ValueError(f'type={type} is not defined')
    elif order == 4 and L == 2:
        BA = commutator(h_list[1], h_list[0])
        ABA = commutator(h_list[0], BA)
        BBA = commutator(h_list[1], BA)
        AAABA = commutator(h_list[0], commutator(h_list[0], ABA))
        AABBA = commutator(h_list[0], commutator(h_list[0], BBA))
        ABABA = commutator(h_list[0], commutator(h_list[1], ABA))
        ABBBA = commutator(h_list[0], commutator(h_list[1], BBA))
        BAABA = commutator(h_list[1], commutator(h_list[0], ABA))
        BABBA = commutator(h_list[1], commutator(h_list[0], BBA))
        BBABA = commutator(h_list[1], commutator(h_list[1], ABA))
        BBBBA = commutator(h_list[1], commutator(h_list[1], BBA))
        c1 = 0.0047*norm(AAABA, ord=type)
        c2 = 0.0057*norm(AABBA, ord=type)
        c3 = 0.0046*norm(ABABA, ord=type)
        c4 = 0.0074*norm(ABBBA, ord=type)
        c5 = 0.0097*norm(BAABA, ord=type)
        c6 = 0.0097*norm(BABBA, ord=type)
        c7 = 0.0173*norm(BBABA, ord=type)
        c8 = 0.0284*norm(BBBBA, ord=type)
        if type == 'spectral':
            error = (c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8) * t**5 / r**4
        elif type == 'fro':
            error = (c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8) * t**5 / r**4 / np.sqrt(d)
        else:
            raise ValueError(f'type={type} is not defined')
    elif order == 4 and L == 3:
        # 81 coefficients for three-term Hamiltonians (Childs et al., arXiv:1912.08854, Prop J.2)
        # Error: ||S_4(t) - e^{-itH}|| <= t^5 * sum_{ijklm} c_{ijklm} * ||[H_i,[H_j,[H_k,[H_l,H_m]]]]||
        FOURTH_ORDER_COEFFS_3TERM = {
            (1,1,1,2,1): 0.0047, (1,1,1,3,1): 0.0047, (1,1,1,3,2): 0.0043,
            (1,1,2,2,1): 0.0057, (1,1,2,3,1): 0.0057, (1,1,2,3,2): 0.0057,
            (1,1,3,2,1): 0.0057, (1,1,3,3,1): 0.0057, (1,1,3,3,2): 0.0057,
            (1,2,1,2,1): 0.0046, (1,2,1,3,1): 0.0046, (1,2,1,3,2): 0.0035,
            (1,2,2,2,1): 0.0074, (1,2,2,3,1): 0.0070, (1,2,2,3,2): 0.0062,
            (1,2,3,2,1): 0.0082, (1,2,3,3,1): 0.0082, (1,2,3,3,2): 0.0082,
            (1,3,1,2,1): 0.0046, (1,3,1,3,1): 0.0046, (1,3,1,3,2): 0.0035,
            (1,3,2,2,1): 0.0070, (1,3,2,3,1): 0.0058, (1,3,2,3,2): 0.0046,
            (1,3,3,2,1): 0.0082, (1,3,3,3,1): 0.0074, (1,3,3,3,2): 0.0074,
            (2,1,1,2,1): 0.0150, (2,1,1,3,1): 0.0150, (2,1,1,3,2): 0.0141,
            (2,1,2,2,1): 0.0161, (2,1,2,3,1): 0.0161, (2,1,2,3,2): 0.0161,
            (2,1,3,2,1): 0.0161, (2,1,3,3,1): 0.0161, (2,1,3,3,2): 0.0161,
            (2,2,1,2,1): 0.0239, (2,2,1,3,1): 0.0239, (2,2,1,3,2): 0.0212,
            (2,2,2,2,1): 0.0315, (2,2,2,3,1): 0.0306, (2,2,2,3,2): 0.0290,
            (2,2,3,2,1): 0.0303, (2,2,3,3,1): 0.0303, (2,2,3,3,2): 0.0303,
            (2,3,1,2,1): 0.0179, (2,3,1,3,1): 0.0179, (2,3,1,3,2): 0.0153,
            (2,3,2,2,1): 0.0232, (2,3,2,3,1): 0.0206, (2,3,2,3,2): 0.0179,
            (2,3,3,2,1): 0.0259, (2,3,3,3,1): 0.0241, (2,3,3,3,2): 0.0241,
            (3,1,1,2,1): 0.0204, (3,1,1,3,1): 0.0204, (3,1,1,3,2): 0.0186,
            (3,1,2,2,1): 0.0225, (3,1,2,3,1): 0.0225, (3,1,2,3,2): 0.0217,
            (3,1,3,2,1): 0.0225, (3,1,3,3,1): 0.0225, (3,1,3,3,2): 0.0225,
            (3,2,1,2,1): 0.0423, (3,2,1,3,1): 0.0423, (3,2,1,3,2): 0.0377,
            (3,2,2,2,1): 0.0585, (3,2,2,3,1): 0.0571, (3,2,2,3,2): 0.0537,
            (3,2,3,2,1): 0.0502, (3,2,3,3,1): 0.0502, (3,2,3,3,2): 0.0502,
            (3,3,1,2,1): 0.0423, (3,3,1,3,1): 0.0423, (3,3,1,3,2): 0.0377,
            (3,3,2,2,1): 0.0681, (3,3,2,3,1): 0.0641, (3,3,2,3,2): 0.0601,
            (3,3,3,2,1): 0.0648, (3,3,3,3,1): 0.0621, (3,3,3,3,2): 0.0628,
        }
        weighted_norm_sum = 0.0
        for (i, j, k, l, m), coeff in FOURTH_ORDER_COEFFS_3TERM.items():
            # Build [H_i, [H_j, [H_k, [H_l, H_m]]]] (1-indexed → 0-indexed)
            comm_lm = commutator(h_list[l-1], h_list[m-1])
            comm_klm = commutator(h_list[k-1], comm_lm)
            comm_jklm = commutator(h_list[j-1], comm_klm)
            comm_ijklm = commutator(h_list[i-1], comm_jklm)
            weighted_norm_sum += coeff * norm(comm_ijklm, ord=type)
        if type == 'spectral':
            error = weighted_norm_sum * t**5 / r**4
        elif type == 'fro':
            error = weighted_norm_sum * t**5 / r**4 / np.sqrt(d)
        else:
            raise ValueError(f'type={type} is not defined')
    else:
        raise ValueError(f'higer order (order={order}) with L={L} is not defined')

    if verbose: print(f'c1={c1}, c2={c2}')

    return error


def bnd_err(r, t, H_list, p, err_type, init_state=None, ob=None, precision=1e-3, return_r=False, return_err=False, use_jax=False):
    if err_type == 'worst':
        error = tight_bound(H_list, p, t, r, 'spectral')
    elif err_type == 'averg':
        error = tight_bound(H_list, p, t, r, 'fro')
    else:
        raise ValueError('err_type should be either worst or average')

    if return_r:
        return r
    if return_err:
        return error

    # print('error: ', error)
    return abs(error - precision)




def commutator(A, B):
    return A @ B - B @ A

# def anticommutator(A, B, to_sparse=False):
def anticommutator(A, B):
    return A @ B + B @ A

def norm(A, ord='spectral'):
    if ord == 'fro':
        return np.linalg.norm(A)
    elif ord == 'spectral':
        return np.linalg.norm(A, ord=2)
    elif ord == '4':
        return np.trace(A @ A.conj().T @ A @ A.conj().T)**(1/4)
    else:
        # raise ValueError('norm is not defined')
        return np.linalg.norm(A, ord=ord)

def triangle_bound(h, k, t, r):
    L = len(h)
    if k == 1:
        if L == 2:
            raise ValueError('k=1 is not defined for L=2')
        elif L == 3:
            c = norm(commutator(h[0], h[1])) + norm(commutator(h[1], h[2])) + norm(commutator(h[2], h[0]))
            error = c * t**2 / (2*r) 
    return error

def trotter_overhead(r: int, p: int, n: int, L: int, count_type='t', verbose=False):
    """
    Calculate the overhead of the Trotter decomposition.

    Parameters:
    r (int): Number of Trotter steps.
    p (int): Order of the Trotter decomposition.  Should be even or 1
    n (int): System size (number of qubits).
    L (int): Number of layers.
    count_type (str): Type of count to return ('layer', 'rz', 't'). Default is 'layer'.
    verbose (bool): If True, print detailed information. Default is False.

    Returns:
    int: The count of the specified type (layers, Rz gates, or T gates).

    Raises:
    ValueError: If n is not even or count_type is invalid.
    """
    if p < 1:
        raise ValueError('p should be 1, 2, 4, 6, ...')
    elif p == 1:
        high_order_overhead = 1
    elif p % 2 != 0:
        raise ValueError('high-order p should be even')
    else:
        high_order_overhead = 2 * 5**(int(p/2)-1)
    n_layers = r * high_order_overhead * 6
    # n_layers = r * 5**(int(p/2)-1) 
    n_rz = r * high_order_overhead * n * 3  # XX+X+Z: each need one Rz gate
    n_cnot = r * high_order_overhead * n * 2  # two CNOTs per two-qubit rotation
    n_t = n_rz * 100  # approximately 100 T gates to synthsis one Rz gate

    if verbose:
        print(f'Number of Trotter steps: {r}, \nNumber of layers: {n_layers},  \nNumber of CNOT: {n_cnot}, \nNumber of Rotation Z: {n_rz}, \nNumber of T gates: {n_t}')

    if count_type == 'layer':
        return n_layers
    elif count_type == 'rz':
        return n_rz
    elif count_type == 'cnot':
        return n_cnot
    elif count_type == 't':
        return n_t
    else:
        raise ValueError('count_type should be either layer, circuit or gate')


import random, sys
import multiprocessing

from cmath import cos, exp, pi, sin, sqrt
from jax.scipy.linalg import expm
# from scipy.linalg import expm
from scipy.sparse import csr_matrix, csc_matrix
import scipy.sparse.linalg as ssla
import scipy

import numpy as np
from numpy import log
from numpy.linalg import matrix_power
np.set_printoptions(precision=6)
FLOATING_POINT_PRECISION = 1e-10

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl

import matplotlib.pyplot as plt

# from quantum_simulation_recipe.bounds import *

def expH(H, t, use_jax=False):
    # # check H is Hermitian
    # if not np.allclose(H, H.conj().T):
    #     raise ValueError('H is not Hermitian')

    if use_jax: 
        if isinstance(H, np.ndarray):
            return jax.scipy.linalg.expm(-1j * t * H)
        else:
            return jax.scipy.linalg.expm(-1j * t * H.to_matrix())
    elif isinstance(H, csr_matrix):
        return scipy.sparse.linalg.expm(-1j * t * H)
    else:
        return scipy.linalg.expm(-1j * t * H)


def pf(h_list, t, r: int, order: int=2, use_jax=False, return_exact=False, verbose=False):
# def pf_r(h_list, t, r: int, order: int=2, use_jax=False, return_exact=False, verbose=False):
    ## if use_jax=False, maybe encounter weired error for n=10. 
    # If your computer support Jax, please set use_jax=True 
    if order == 1:
        list_U = [expH(herm, t/r, use_jax=use_jax) for herm in h_list]
        # appro_U_dt = np.linalg.multi_dot(list_U)
        appro_U_dt = sparse_multi_dot(list_U)
        if isinstance(appro_U_dt, csr_matrix):
            appro_U = appro_U_dt**r
        else:
            if use_jax:
                appro_U = jnp.linalg.matrix_power(appro_U_dt, r)
            else:
                appro_U = np.linalg.matrix_power(appro_U_dt, r)
    elif order == 2:
        list_U = [expH(herm, t/(2*r), use_jax=use_jax) for herm in h_list]
        if verbose: print('----expm Herm finished----')
        appro_U_dt_forward = sparse_multi_dot(list_U)
        appro_U_dt_reverse = sparse_multi_dot(list_U[::-1])
        # appro_U_dt = list_U[0] @ list_U[1]
        if verbose: print('----matrix product finished----')
        if isinstance(appro_U_dt_forward, csr_matrix):
            appro_U = (appro_U_dt_forward @ appro_U_dt_reverse)**r
        else:
            if use_jax:
                appro_U = jnp.linalg.matrix_power(appro_U_dt_reverse @ appro_U_dt_forward, r)
            else:
                appro_U = np.linalg.matrix_power(appro_U_dt_reverse @ appro_U_dt_forward, r)
        if verbose: print('----matrix power finished----')
    else: 
        raise ValueError('higher order is not defined')

    if return_exact:
        exact_U = expH(sum(h_list), t, use_jax=use_jax)
        return appro_U, exact_U
    else:
        return appro_U

def pf_high(h_list, t: float, r: int, order: int, use_jax=False, verbose=False):
    dt = t/r
    if order != 1 and order != 2:
        # print('order: ', order) 
        u_p = 1/(4-4**(1/(order-1)))
        if verbose: print(u_p)
    if order == 1:
        pf1 = pf(h_list, t, r, order=1, use_jax=use_jax)
        return pf1
    elif order == 2:
        pf2 = pf(h_list, t, r, order=2, use_jax=use_jax)
        return pf2
    elif order == 4:
        pf2 = pf(h_list, u_p*dt, 1, use_jax=use_jax)
        if use_jax:
            pf2_2 = jnp.linalg.matrix_power(pf2, 2)
            pf4 = jnp.linalg.matrix_power(pf2_2 @ pf(h_list, (1-4*u_p)*dt, 1) @ pf2_2, r)
        else:
            pf2_2 = np.linalg.matrix_power(pf2, 2)
            pf4 = np.linalg.matrix_power(pf2_2 @ pf(h_list, (1-4*u_p)*dt, 1) @ pf2_2, r)
        # # be careful **r not work as matrix power
        # (pf(H_list, u_4*dt, 1)**2 @ pf(H_list, (1-4*u_4)*dt, 1) @ pf(H_list, u_4*dt, 1)**2)**r  
        return pf4
    elif order == 6:
        pf4 = pf_high(h_list, u_p*dt, 1, order=4, use_jax=use_jax)
        pf4_mid = pf_high(h_list, (1-4*u_p)*dt, 1, order=4, use_jax=use_jax)
        if use_jax:
            pf4_2 = jnp.linalg.matrix_power(pf4, 2)
            pf6 = jnp.linalg.matrix_power(pf4_2 @ pf4_mid @ pf4_2, r)
        else:
            pf4_2 = np.linalg.matrix_power(pf4, 2)
            pf6 = np.linalg.matrix_power(pf4_2 @ pf4_mid @ pf4_2, r)
        return pf6
    elif order == 8:
        pf6 = pf_high(h_list, u_p*dt, 1, order=6, use_jax=use_jax)
        pf6_mid = pf_high(h_list, (1-4*u_p)*dt, 1, order=6, use_jax=use_jax)
        if use_jax:
            pf6_2 = jnp.linalg.matrix_power(pf6, 2)
            pf8 = jnp.linalg.matrix_power(pf6_2 @ pf6_mid @ pf6_2, r)
        else:
            pf6_2 = np.linalg.matrix_power(pf6, 2)
            pf8 = np.linalg.matrix_power(pf6_2 @ pf6_mid @ pf6_2, r)
        return pf8
    else: 
        raise ValueError(f'higher order={order} is not defined')

def sparse_multi_dot(sparse_matrices):
    '''
    计算一个列表中所有矩阵的乘积
    '''
    product = sparse_matrices[0]
    for matrix in sparse_matrices[1:]:
        product = product.dot(matrix)
    return product
    # return product.toarray()


# ── Empirical error & helper utilities (merged from utils.py) ─────────────────

def expect_value(ob, state):
    expval = state.conj().T @ ob @ state
    if expval.imag > 1e-7:
        print('imaginary part of expectation value is', expval.imag)
        raise ValueError('Expectation value is not real')
    return expval.real

def emp_err(r, t, H_list, p, err_type, init_state=None, ob=None, precision=1e-3, return_r=False, return_err=False, use_jax=False):
    ideal_U = expH(sum(H_list), t, use_jax=use_jax)
    appro_U = pf_high(H_list, t, r, p, use_jax=use_jax)
    if err_type == 'op':
        error = np.linalg.norm(appro_U - ideal_U, ord=2)
    else:
        ideal_state = ideal_U @ init_state
        appro_state = appro_U @ init_state
        if err_type == 'state':
            error = np.linalg.norm(appro_state - ideal_state, ord=2)
        elif err_type == 'expval':
            error = abs(expect_value(ob, ideal_state) - expect_value(ob, appro_state))
        else:
            raise ValueError('Error type not recognized')

    if return_r:
        return r
    if return_err:
        return error

    return abs(error - precision)


def binary_search_opt_r(f, left, right, tol=2, max_iter=1000, verbose=False):
    """
    Minimize a convex function f(r) using binary search, where r is a positive integer.

    Parameters:
    f: The convex function to minimize
    left: The starting left bound for binary search
    right: The starting right bound for binary search
    tol: The tolerance for stopping criterion (default is 1)
    max_iter: Maximum number of iterations to avoid infinite loops

    Returns:
    r_star: The value of r that minimizes f(r)
    """
    print('-------binary_search_opt_r-------')

    # Check if the function at left is decreasing or not
    if f(left) < f(left + 1):  # If f(left) is not decreasing, reduce left
        left //= 10
        print('shrink left to ', left)
        if left < 1:  # Ensure that we don't go below 1
            left = 1

    # Check if the function at right is increasing or not
    while f(right) > f(right + 1):  # If f(right) is not increasing, reduce right
        right *= 10
        print('enlarge right to ', right)

    # Perform binary search
    iter_count = 0
    while right - left > tol and iter_count < max_iter:
        if verbose: print(left, right)
        mid1 = left + (right - left) // 3  # Use integer division for integer values of r
        mid2 = right - (right - left) // 3

        if f(mid1) < f(mid2):
            right = mid2
        else:
            left = mid1

        iter_count += 1

    if iter_count == max_iter:
        print('Maximum number of iterations reached. Returning the closest integer to the minimum value.')

    # After the loop ends, return the closest integer to the minimum value
    r_star = (left + right) // 2  # Return as an integer
    print('error is', f(r_star), 'at r =', r_star)
    return r_star

def vec2dm(vec, to_matrix=True):
    if to_matrix:
        return np.outer(vec, vec.conj())
    else:
        return vec.operator()

def normalize(data):
    square_list = [abs(a)**2 for a in data]
    s = sum(square_list)
    return square_list/s

def ob_dt(ob_list, t_list, ord=1):
    """time derivative of observable expectation

    Args:
        ob_list (_type_): _description_
        t_list (_type_): _description_

    Returns:
        ob_dt_list: _description_
    """
    if ord == 1:
        ob_dt_list = [(ob_list[i + 1] - ob_list[i]) / (t_list[-1]/len(t_list))  for i in range(len(ob_list) - 1)]
    elif ord == 2:
        ob_dt_list = [(ob_list[i + 2] - 2*ob_list[i + 1] + ob_list[i]) / (0.5*t_list[-1]/len(t_list))  for i in range(len(ob_list) - 2)]
    return ob_dt_list
