"""Stationary points of the primary-mode transfer, found in exact/high precision.

EP      : exact algebra of finite sums c[p,h] * k**p * exp(i*h*k) with
          Gaussian-rational c (products and derivatives are exact).
isolate : interval-assisted isolation of all real zeros of an EP on (0, cap].
Transfer: T_p(kappa) of one gradient stencil, the resultant whose zeros contain
          all stationary points of T_p, and the acceptance test |1-T_p| <= eps.

An unresolved interval, a multiple root or a possible meeting of the two modes
always leads to rejection, never to silent acceptance.
"""
from fractions import Fraction as F
from math import factorial, comb
from dataclasses import dataclass
import mpmath as mp


def q(value):
    return value if isinstance(value,Q) else Q(F(value),F(0))


@dataclass(frozen=True)
class Q:
    re: F=F(0)
    im: F=F(0)

    def __add__(self,other):
        other=q(other); return Q(self.re+other.re,self.im+other.im)
    __radd__=__add__
    def __neg__(self): return Q(-self.re,-self.im)
    def __sub__(self,other): return self+-q(other)
    def __mul__(self,other):
        other=q(other)
        return Q(self.re*other.re-self.im*other.im,self.re*other.im+self.im*other.re)
    __rmul__=__mul__
    def __bool__(self): return bool(self.re or self.im)


class EP:
    """Sum c[p,h] k**p exp(i*h*k), exact Gaussian rational c."""
    def __init__(self,terms=None):
        self.terms={key:q(value) for key,value in (terms or {}).items() if q(value)}
    def __add__(self,other):
        other=other if isinstance(other,EP) else EP({(0,0):other})
        terms=self.terms.copy()
        for key,v in other.terms.items(): terms[key]=terms.get(key,Q())+v
        return EP(terms)
    __radd__=__add__
    def __neg__(self): return EP({key:-v for key,v in self.terms.items()})
    def __sub__(self,other): return self+-as_ep(other)
    def __rsub__(self,other): return as_ep(other)+-self
    def __mul__(self,other):
        other=as_ep(other); result={}
        for (p,h),a in self.terms.items():
            for (r,j),b in other.terms.items():
                key=(p+r,h+j); result[key]=result.get(key,Q())+a*b
        return EP(result)
    __rmul__=__mul__
    def __pow__(self,power):
        if power==0: return as_ep(1)
        if power==1: return self
        if power==2: return self*self
        raise ValueError('Only powers 0,1,2 are needed.')
    def diff(self):
        result={}
        for (p,h),v in self.terms.items():
            if p: result[p-1,h]=result.get((p-1,h),Q())+p*v
            if h: result[p,h]=result.get((p,h),Q())+Q(F(0),F(h))*v
        return EP(result)
    def real_terms(self):
        for (p,h),v in self.terms.items():
            if h==0:
                assert not v.im
                if v.re: yield p,0,'cos',v.re
            elif h>0:
                minus=self.terms.get((p,-h),Q())
                assert minus==Q(v.re,-v.im)
                if v.re: yield p,h,'cos',2*v.re
                if v.im: yield p,h,'sin',-2*v.im
    def taylor_coefficient(self,n):
        result=F(0)
        for (p,h),v in self.terms.items():
            if n<p: continue
            power=n-p
            real=(v.re,-v.im,-v.re,v.im)[power%4]
            result+=real*F(h**power,factorial(power))
        return result
    def derivative_bound(self,n,cap):
        """Upper bound on |f^(n)| for real |k|<=cap; exp(i*h*k) has modulus 1."""
        total=mp.mpf(0)
        for (p,h),v in self.terms.items():
            magnitude=mpf(abs(v.re)+abs(v.im))
            for j in range(min(n,p)+1):
                total+=magnitude*comb(n,j)*factorial(p)/factorial(p-j)*cap**(p-j)*abs(h)**(n-j)
        return total


def as_ep(value): return value if isinstance(value,EP) else EP({(0,0):q(value)})
def cos(h): return EP({(0,h):F(1,2),(0,-h):F(1,2)}) if h else as_ep(1)
def sin(h): return EP({(0,h):Q(F(0),F(-1,2)),(0,-h):Q(F(0),F(1,2))}) if h else EP()
K=EP({(1,0):1})


def mpf(value):
    value=F(value); return mp.mpf(value.numerator)/value.denominator


def ivq(value):
    value=F(value); return mp.iv.mpf(value.numerator)/mp.iv.mpf(value.denominator)


def bounds(value): return mp.mpf(value._mpi_[0]),mp.mpf(value._mpi_[1])
def abs_upper(value):
    lo,hi=bounds(value); return max(abs(lo),abs(hi))


class Evaluator:
    def __init__(self,polynomial):
        self.terms=list(polynomial.real_terms())
        self._iv_precision=None
    def value(self,x):
        waves={(h,t):(mp.cos(h*x) if t=='cos' else mp.sin(h*x)) for _,h,t,_ in self.terms}
        return mp.fsum(mpf(c)*x**p*waves[h,t] for p,h,t,c in self.terms)
    def interval_point(self,x,waves=None):
        x=mp.iv.mpf(str(x))
        if waves is None:
            waves={(h,t):(mp.iv.cos(h*x) if t=='cos' else mp.iv.sin(h*x)) for _,h,t,_ in self.terms}
        if self._iv_precision!=mp.iv.dps:
            self._iv_terms=[(p,h,t,ivq(c)) for p,h,t,c in self.terms]
            self._iv_precision=mp.iv.dps
        total=mp.iv.mpf(0)
        powers={p:x**p for p,_,_,_ in self._iv_terms}
        for p,h,t,c in self._iv_terms: total+=c*powers[p]*waves[h,t]
        return total


def bisect_root(function,a,b,tolerance):
    fa=function(a)
    for _ in range(600):
        middle=(a+b)/2; fm=function(middle)
        if b-a<=tolerance: return a,b
        if fm==0: return max(a,middle-tolerance/4),min(b,middle+tolerance/4)
        if (fa<0)==(fm<0): a,fa=middle,fm
        else: b=middle
    raise RuntimeError('Root bisection did not converge')


def isolate(polynomial,cap,dps=60,root_digits=30,taylor_order=18,max_nodes=30000):
    """Interval-assisted isolation; unresolved multiple roots are never accepted.

    An exact Taylor coefficient and a global derivative remainder bound handle
    the high-order origin zero, rather than discarding an arbitrary neighborhood.
    Decimal endpoints/rounding in scalar remainder bounds mean this is numerical
    interval-assisted evidence, not a formal outward-rounded continuum proof.
    """
    mp.mp.dps=dps; mp.iv.dps=dps
    cap=mp.mpf(cap); tolerance=mp.mpf(10)**(-root_digits)
    if not polynomial.terms: return dict(complete=False,unresolved=[['0',str(cap)]],reason='identically zero resultant')
    origin_order=next((n for n in range(100) if polynomial.taylor_coefficient(n)),None)
    if origin_order is None: raise RuntimeError('Origin deflation order exceeds limit')
    leading=abs(mpf(polynomial.taylor_coefficient(origin_order)))
    # Additional exact Taylor coefficients avoid an excessively tiny excluded
    # interval, where evaluating a high-order trigonometric zero would cancel.
    extension=24
    higher=[abs(mpf(polynomial.taylor_coefficient(j))) for j in
            range(origin_order+1,origin_order+extension+1)]
    start=min(cap/8,mp.mpf('.125'))
    for _ in range(200):
        remainder=mp.fsum(v*start**j for j,v in enumerate(higher,1))
        tail_order=origin_order+extension+1
        remainder+=start**(extension+1)*polynomial.derivative_bound(tail_order,start)/factorial(tail_order)
        if remainder<leading/4: break
        start/=2
    else: raise RuntimeError('Could not enclose the origin Taylor remainder')
    derivatives=[polynomial]
    for _ in range(taylor_order+2): derivatives.append(derivatives[-1].diff())
    evaluators=[Evaluator(p) for p in derivatives]
    wave_keys={(h,t) for ev in evaluators[:taylor_order+2] for _,h,t,_ in ev.terms}
    tail0=polynomial.derivative_bound(taylor_order+1,cap)/factorial(taylor_order+1)
    tail1=polynomial.derivative_bound(taylor_order+2,cap)/factorial(taylor_order+1)
    root_intervals=[]; unresolved=[]; todo=[(start,cap)]; nodes=0
    while todo:
        a,b=todo.pop(); nodes+=1
        if nodes>max_nodes:
            unresolved.extend((str(a),str(b)) for a,b in todo+[(a,b)]); break
        mid=(a+b)/2; width=(b-a)/2
        x=mp.iv.mpf(str(mid))
        waves={(h,t):(mp.iv.cos(h*x) if t=='cos' else mp.iv.sin(h*x)) for h,t in wave_keys}
        values=[ev.interval_point(mid,waves) for ev in evaluators[:taylor_order+2]]
        radius=mp.fsum(abs_upper(values[j])*width**j/factorial(j) for j in range(1,taylor_order+1))
        radius+=tail0*width**(taylor_order+1)
        flo,fhi=bounds(values[0])
        if flo>radius or fhi<-radius: continue
        derivative_radius=mp.fsum(abs_upper(values[j+1])*width**j/factorial(j) for j in range(1,taylor_order+1))
        derivative_radius+=tail1*width**(taylor_order+1)
        dlo,dhi=bounds(values[1])
        if dlo>derivative_radius or dhi<-derivative_radius:
            alo,ahi=bounds(evaluators[0].interval_point(a))
            blo,bhi=bounds(evaluators[0].interval_point(b))
            if (ahi<0 and blo>0) or (alo>0 and bhi<0):
                root_intervals.append(bisect_root(evaluators[0].value,a,b,tolerance))
                continue
            if (alo>0 and blo>0) or (ahi<0 and bhi<0): continue
            # An uncertain endpoint sign must not be mistaken for an exact root.
        if b-a<tolerance:
            unresolved.append((str(a),str(b))); continue
        todo.extend(((mid,b),(a,mid)))
    ordered=[]
    for a,b in sorted(root_intervals):
        if ordered and a<=ordered[-1][1]+tolerance:
            ordered[-1]=(min(a,ordered[-1][0]),max(b,ordered[-1][1]))
        else: ordered.append((a,b))
    return dict(complete=not unresolved,roots=[[str(a),str(b)] for a,b in ordered],
                unresolved=unresolved,origin_order=origin_order,origin_excluded_to=str(start),
                origin_remainder_bound=str(remainder),origin_leading_magnitude=str(leading),
                interval_nodes=nodes,dps=dps,root_digits=root_digits)


class Transfer:
    """Primary-mode convection transfer of a rational gradient stencil.

    kappa*T_p = w solves w**2 - V*w - U = 0 with
        U = 2*sum_r beta_r*(cos((r-1)k) - cos(rk)),  V = -2*sum_r gamma_r*sin(rk).
    """
    def __init__(self, beta, gamma):
        beta, gamma = list(map(F, beta)), list(map(F, gamma))
        first_moment = (sum(((2*r-1)*v for r, v in enumerate(beta, 1)), F(0))
                        - 2*sum((r*v for r, v in enumerate(gamma, 1)), F(0)))
        if first_moment != 1:
            raise ValueError('The stencil is not a consistent first derivative.')
        self.beta, self.gamma = beta, gamma
        self.U = sum((2*b*(cos(r-1)-cos(r)) for r, b in enumerate(beta, 1)), EP())
        self.V = sum((-2*g*sin(r) for r, g in enumerate(gamma, 1)), EP())
        # dT_p/dk = 0  <=>  M*w + N = 0; eliminate w to obtain the resultant.
        M = self.V-K*self.V.diff()
        N = 2*self.U-K*self.U.diff()
        self.resultant = N*N+self.V*N*M-self.U*M*M
        self.discriminant = self.V*self.V+4*self.U
        self.eU, self.eV = Evaluator(self.U), Evaluator(self.V)

    def value(self, k):
        k = mp.mpf(k)
        if k == 0:
            return mp.mpf(1)
        U, V = self.eU.value(k), self.eV.value(k)
        return (V+mp.sqrt(V*V+4*U))/(2*k)

    def validate(self, band_pi, eps, dps=60, allowance='2e-13', **kwargs):
        """Evaluate |1-T_p| at every stationary point and at the band edge."""
        mp.mp.dps = dps; mp.iv.dps = dps
        cap = mpf(str(band_pi))*mp.pi
        stationary = isolate(self.resultant, cap, dps=dps, **kwargs)
        meeting = isolate(self.discriminant, cap, dps=dps, **kwargs)
        complete = (stationary['complete'] and meeting['complete']
                    and not meeting['roots'])
        points = [cap]+[(mp.mpf(a)+mp.mpf(b))/2 for a, b in stationary.get('roots', [])]
        errors = []
        for k in points:
            value = self.value(k)
            if abs(mp.im(value)) > mp.mpf('1e-40'):
                complete = False
            errors.append((abs(value-1), k))
        peak, location = max(errors, key=lambda item: item[0])
        return dict(complete=bool(complete),
                    accepted=bool(complete and peak-mpf(str(eps)) <= mp.mpf(allowance)),
                    max_error=mp.nstr(peak, 40), max_error_k_over_pi=mp.nstr(location/mp.pi, 40),
                    stationary_points=[mp.nstr(k/mp.pi, 32) for k in points[1:]],
                    violating=[float(k) for e, k in errors if e > mpf(str(eps))+mp.mpf(allowance)],
                    intervals=stationary.get('interval_nodes'),
                    origin_order=stationary.get('origin_order'))


def first_threshold(beta, gamma, eps, cap_pi=1.99):
    """Connected bandwidth (in units of pi) of a FIXED stencil at tolerance eps.

    The first crossing of |1-T_p| = eps is bracketed between consecutive
    stationary points, where the error is monotone, and then bisected.
    """
    model = Transfer(beta, gamma)
    mp.mp.dps = 60
    cap = mpf(str(cap_pi))*mp.pi
    stationary = isolate(model.resultant, cap)
    meeting = isolate(model.discriminant, cap)
    if not stationary['complete'] or not meeting['complete'] or meeting['roots']:
        raise RuntimeError('Unresolved stationary points or meeting modes.')
    points = [(mp.mpf(a)+mp.mpf(b))/2 for a, b in stationary['roots']]+[cap]
    level = mpf(str(eps))
    error = lambda k: abs(model.value(k)-1)-level
    previous = mp.mpf(0)
    for point in points:
        if error(point) > 0:
            a, b = bisect_root(error, previous, point, mp.mpf('1e-35'))
            return float((a+b)/(2*mp.pi))
        previous = point
    raise RuntimeError('Tolerance not reached below the cap.')
