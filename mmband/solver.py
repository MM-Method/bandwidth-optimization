"""Periodic 1D convection-diffusion with point values p and cell averages q (RK4)."""
from math import erf

import numpy as np


def gradient(p, q, h, beta, gamma):
    G = sum(b*(np.roll(q, 1-r)-np.roll(q, r)) for r, b in enumerate(beta, 1))
    return (G-sum(g*(np.roll(p, -r)-np.roll(p, r)) for r, g in enumerate(gamma, 1)))/h


def second_derivative(p, q, h, d, b, c):
    H = d*p+sum(v*(np.roll(q, 1-r)+np.roll(q, r)) for r, v in enumerate(b, 1))
    return (H+sum(v*(np.roll(p, -r)+np.roll(p, r)) for r, v in enumerate(c, 1)))/h**2


def rhs(u, a, nu, h, scheme):
    """q[j] is the average over [x_j, x_{j+1}]."""
    p, q = u
    beta, gamma, d, b, c = scheme
    G = gradient(p, q, h, beta, gamma)
    dp = -a*G
    if nu:
        dp = dp+nu*second_derivative(p, q, h, d, b, c)
    flux = a*p-nu*G
    return np.array([dp, -(np.roll(flux, -1)-flux)/h])


def advance(u, a, nu, h, dt, steps, scheme):
    """Classical four-stage Runge-Kutta method."""
    for _ in range(steps):
        k1 = rhs(u, a, nu, h, scheme)
        k2 = rhs(u+dt/2*k1, a, nu, h, scheme)
        k3 = rhs(u+dt/2*k2, a, nu, h, scheme)
        k4 = rhs(u+dt*k3, a, nu, h, scheme)
        u = u+dt/6*(k1+2*k2+2*k3+k4)
    return u


def symbol(k, h, a, nu, scheme):
    """2x2 Fourier matrices of the semidiscrete operator, cell phase at x_j."""
    beta, gamma, d, b, c = [np.asarray(v, float) for v in scheme]
    z = (np.asarray(k)*h)[:, None]
    r, s = np.arange(1, len(beta)+1), np.arange(1, len(gamma)+1)
    A = -2j*np.sin(z*s)@gamma
    B = 2j*np.sin(z*(r-.5))@beta
    C = d+2*np.cos(z*s)@c
    D = 2*np.cos(z*(r-.5))@b
    delta = 2j*np.sin(z[:, 0]/2)
    L = np.empty((len(z), 2, 2), complex)
    L[:, 0, 0] = -a/h*A+nu/h**2*C
    L[:, 0, 1] = -a/h*B+nu/h**2*D
    L[:, 1, 0] = delta*(-a/h+nu/h**2*A)
    L[:, 1, 1] = nu/h**2*delta*B
    return L


def gaussian_moments(x, h, t, a, nu, sigma0, length):
    """Exact periodic point values and cell averages of the moving Gaussian."""
    sigma = (sigma0**2+2*nu*t)**.5
    images = length*np.arange(-3, 4)
    s = (x-a*t+length/2) % length-length/2
    p = sum(sigma0/sigma*np.exp(-(s+w)**2/(2*sigma**2)) for w in images)
    primitive = np.vectorize(lambda y: erf(y/(2**.5*sigma)))
    q = sum(sigma0*(np.pi/2)**.5/h*(primitive(s+h+w)-primitive(s+w)) for w in images)
    return np.array([p, q])
