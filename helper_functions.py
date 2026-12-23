import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import scipy.signal as scs
from scipy.optimize import minimize


#-------------------- concatenate matrices and initial value into an array with dimesion 2*N^2+N*M+r, and vice versa --------------------
def w_to_vec(K,L,B,xd0):
    vec = np.concatenate((K,L,B,xd0),axis=None)
    return vec

def vec_to_w(vec,N,M):
    k = N**2
    K = vec[0:k].reshape(N,N)
    L = vec[k:2*k].reshape(N,N)
    B = vec[2*k:2*k+N*M].reshape(N,M)
    xd0 = vec[2*k+N*M:]
    return K, L, B, xd0

#-------------------- cost-functional --------------------
def J2(v,v_ref,lam):
    diff = v - v_ref
    return lam * 0.5 * np.sum(diff**2)

def evaluate_cost(y,ydata,v,v_ref,lam,h):
    """ trapezoidal rule for the integral in the cost functional """
    y_diff = y - ydata
    y_square = np.sum(y_diff**2, axis=0)
    cost = 0.5 * h * np.sum( (y_square[:-1] + y_square[1:] ) / 2)
    if lam > 0:
        cost += J2(v,v_ref,lam)
    return cost

#-------------------- state and adjoint equation --------------------
def solve_forward(J,R,B,xd0,r,u,N,steps,h):
    """ implicit midpoint rule for solving the state equation
        the try block checks whether J and R are admissble matrices
        (the second system is more sensitive to singular matrices)
    """
    x = np.zeros((N,steps+1))
    x[:r,0] = xd0

    A = (J - R)
    try:
        x[r:,0] = np.linalg.solve(-A[r:,r:], A[r:,:r] @ xd0 + B[r:,:] @ u[:,0]) # compute x_{a,0}

        E = np.zeros((N, N))
        E[:r, :r] = np.eye(r)
        
        Wm = E - h * 0.5 * A
        Wp = E + h * 0.5 * A
        lu, piv = sp.linalg.lu_factor(Wm)

        for i in range(steps):
            x[:,i+1] = sp.linalg.lu_solve((lu, piv), Wp @ x[:,i] + B @ (u[:,i] + u[:,i+1]) * h * 0.5 )
        # print("algebraic constraints are satisfied: ", np.linalg.norm(A[r:, :] @ x[:, i] + B[r:, :] @ u[:, i]))

        y = B.T @ x
        return x, y, lu, piv
    except np.linalg.LinAlgError:
        print("J_22 - R_22 is (almost) singular") 
        return None, None, None, None

def solve_backward(J,R,B,lu,piv,r,y,ydata,N,steps,h):
    """ implicit midpoint rule for solving the adjoint equation
        try block is not required since we were able to solve state equation 
    """
    p = np.zeros((N,steps+1))

    y_diff = y - ydata
    A = (J.T - R.T)
    p[r:,-1] = np.linalg.solve(-A[r:,r:], B[r:,:] @ y_diff[:,-1] ) # compute p_{a,T}

    E = np.zeros((N, N))
    E[:r, :r] = np.eye(r)

    Wp = E + h * 0.5 * A

    for i in range(steps,0,-1):
        p[:,i-1]  = sp.linalg.lu_solve((lu, piv), Wp @ p[:,i] + B @ (y_diff[:,i-1] + y_diff[:,i]) * h * 0.5,trans=1)
    # print("algebraic constraints are satisfied: ", np.linalg.norm(A[r:, :] @ p + B[r:, :] @ y_diff)

    return p

#-------------------- gradients -------------------- (without v )

def compute_gradient(J,R,B,xd0,r,x,p,u,y,ydata,h):
    Grad_J = compute_gradient_J(J,p,x,h) 
    Grad_R = compute_gradient_R(Grad_J,R,p,x,h)
    Grad_B = compute_gradient_B(B,p,x,u,y,ydata,h)
    Grad_x0 = compute_gradient_xd0(xd0,p,r)
    return Grad_J, Grad_R, Grad_B, Grad_x0

def compute_gradient_J(J,p,x,h):
    G =  ( p[:,:-1] @ x[:,:-1].T + p[:,1:] @ x[:,1:].T ) * h * 0.5 
    return G
    
def compute_gradient_R(Grad_J,R,p,x,h):
    #G = -( p[:,:-1] @ x[:,:-1].T + p[:,1:] @ x[:,1:].T ) * h * 0.5
    G = - Grad_J
    return G

def compute_gradient_B(B,p,x,u,y,ydata,h):
    G = ( p[:,:-1] @ u[:,:-1].T + x[:,:-1] @ (y - ydata)[:,:-1].T + p[:,1:] @ u[:,1:].T + x[:,1:] @ (y - ydata)[:,1:].T ) * h * 0.5
    return G

def compute_gradient_xd0(xd0,p,r):
    G = p[:r,0]
    return G

#-------------------- own CG implementation with Armijo rule--------
def nonlinear_CG(v,r,ydata,u,maxGradSteps,N,M,steps,h,v_ref=None,lam=0,print_cost=100):
    """ nonlinear CG with PR+ and armijo rule and restart; this implementation does not consider the calculation of sigma_min"""
    cost_vec = []

    K, L, B, xd0 = vec_to_w(v,N,M)
    J = K - K.T
    R = L @ L.T
    
    x, y, lu, piv = solve_forward(J,R,B,xd0,r,u,N,steps,h) 
    cost_current = evaluate_cost(y,ydata,v,v_ref,lam,h)

    cost_vec.append(cost_current)
    print("case r = ",r)
    print(f"first cost, {cost_current:.2e}")
    
    i = 0
    while  i < maxGradSteps and (cost_current > 1e-8*cost_vec[0]):
        
        # solve adjoint equation and compute gradient 
        p = solve_backward(J,R,B,lu,piv,r,y,ydata,N,steps,h)
        Grad_J, Grad_R, Grad_B, Grad_xd0 = compute_gradient(J,R,B,xd0,r,x,p,u,y,ydata,h)
        Grad_K = (Grad_J - Grad_J.T)
        Grad_L = (Grad_R + Grad_R.T) @ L
        grad_v = w_to_vec(Grad_K,Grad_L,Grad_B,Grad_xd0)
        if lam > 0:
            grad_v += lam * ( v - v_ref)

        if np.max(np.abs(grad_v)) < 1e-10: # minimum or stationary point
            break

        # define direction of descent or compute CG direction
        if i==0 or i%20 == 0: # first step is gradient step
            dir_v = -grad_v
        else:
            y_k = grad_v - grad_v_old
            beta = (grad_v.T @ y_k) / (grad_v_old.T @ grad_v_old) # PR+
            beta = max(0.0, beta)
            dir_v = -grad_v + beta * dir_v
            if grad_v.T @ dir_v >= 0: # check descent ; necessary since strong wolfe condtion is not checked
                dir_v = -grad_v
        grad_v_old = grad_v

        v, x , y, lu, piv, cost_current, fail_flag = armijo_step(x,y,v,dir_v,grad_v,v_ref,lam,r,u,N,M,steps,h,cost_current,ydata)

        if fail_flag: # try the direction of descent
            dir_v = -grad_v
            v, x , y, lu, piv, cost_current, fail_flag = armijo_step(x,y,v,dir_v,grad_v,v_ref,lam,r,u,N,M,steps,h,cost_current,ydata)
            if fail_flag:
                K, L, B, xd0 = vec_to_w(v,N,M)
                J = K - K.T
                R = L @ L.T
                print(f"stopped at i={i}: Armijo failed, |g|_inf={np.max(np.abs(grad_v)):.2e}, cost={cost_current:.2e}")
                cost_vec.append(cost_current)
                i += 1 
                break


        K, L, B, xd0 = vec_to_w(v,N,M)
        J = K - K.T
        R = L @ L.T

        if i % print_cost == 0:
            print(f"i={i}, cost={cost_current:.2e} ")
        cost_vec.append(cost_current)
        i += 1

    print('---------End of simulation ------------')
    print('y diff max end', np.max(np.abs(y-ydata)))
    print(f"cost, {cost_current:.2e}, opt iterations: {i}")
    print("")
    return J, R, B, xd0, cost_vec


def armijo_step(x,y,v,dir_v,grad_v,v_ref,lam,r,u,N,M,steps,h,cost_current,ydata):
    eps, gamma, sigma = 1e-10, 1e-4, 1.

    def evaluate(sigma):
        vn = v + sigma*dir_v # new v
        Kn, Ln, Bn, xd0n = vec_to_w(vn,N,M)
        Jn = Kn - Kn.T
        Rn = Ln @ Ln.T
    
        xn, yn, lu, piv = solve_forward(Jn,Rn,Bn,xd0n,r,u,N,steps,h) 
        if xn is None: # J_22-R_22 is (almost) singular; not a valid step
            cost_new = np.inf 
        else:
            cost_new = evaluate_cost(yn,ydata,vn,v_ref,lam,h)
        return vn, xn, yn, lu, piv, cost_new
    vn, xn, yn, lu, piv, cost_new = evaluate(sigma)
    scalar = grad_v.T @ dir_v
    while (cost_new - cost_current > gamma * sigma * scalar) and (sigma > eps): # armijo rule
        sigma *= 1/2 

        vn = v + sigma*dir_v # new v
        Kn, Ln, Bn, xd0n = vec_to_w(vn,N,M)
        Jn = Kn - Kn.T
        Rn = Ln @ Ln.T
        
        xn, yn , lu, piv = solve_forward(Jn,Rn,Bn,xd0n,r,u,N,steps,h)
        if xn is None:
            cost_new = np.inf
        else:
            cost_new = evaluate_cost(yn,ydata,vn,v_ref,lam,h)

    if sigma < eps:
        print('Armijo failed (sigma too small)')
        print("norm of the gradient: ",np.linalg.norm(grad_v))
        return v, x, y, None, None, cost_current, True
    
    return vn, xn, yn, lu, piv, cost_new, False


#--------------------finding the minimum using 'scipy.optimize.minimize' function

def fun(v,r,ydata,v_ref,lam,u,N,M,steps,h,stats,flag_sigma=True): 
        epsilon = 1e-8                              # epsilon 
        stats["calls"] += 1                         # increse the calls counter; see next function

        K, L, B, xd0 = vec_to_w(v,N,M)
        J = K - K.T
        R =  (L @ L.T)
                           
        if flag_sigma and N != r:
            A22 = (J - R)[r:, r:]
            stats["sigma_min"].append(np.linalg.svd(A22, compute_uv=False)[-1])
        else:
            stats["sigma_min"].append(np.inf)

        # idea: try a smaller step
        if stats["sigma_min"][-1] < epsilon:
            stats["singular"] += 1   
            return 1e10, np.zeros_like(v)

        x, y , lu, piv = solve_forward(J,R,B,xd0,r,u,N,steps,h) 

        # idea: try a smaller step
        if x is None or not np.all(np.isfinite(y)):
            stats["singular"] += 1   
            return 1e10, np.zeros_like(v)

        cost_current = evaluate_cost(y,ydata,v,v_ref,lam,h)
        p = solve_backward(J,R,B,lu,piv,r,y,ydata,N,steps,h)

        Grad_J, Grad_R, Grad_B, Grad_xd0 = compute_gradient(J,R,B,xd0,r,x,p,u,y,ydata,h)
        Grad_K = (Grad_J - Grad_J.T)
        Grad_L = (Grad_R + Grad_R.T) @ L
        v_gradient = w_to_vec(Grad_K,Grad_L,Grad_B,Grad_xd0)
        if lam > 0:
            v_gradient += lam * (v - v_ref)

        return cost_current, v_gradient

def run_minimize(v_init,r,ydata,u,N,M,steps,h,maxiter,flag_sigma=True,v_ref=None,lam=0,gtol=0,ftol=0):

    stats = {"calls": 0, "singular": 0, "sigma_min": []}
    cost_vec = [] 
    first_cost = fun(v_init,r,ydata,v_ref,lam,u,N,M,steps,h,stats,flag_sigma)[0]
    cost_vec.append(first_cost)

    def callback(intermediate_result): # get the cost for the current step
        cost_vec.append(intermediate_result.fun)

    res = minimize(
            fun,
            v_init,
            args = (r,ydata,v_ref,lam,u,N,M,steps,h,stats,flag_sigma),
            jac = True,            # the second output of fun is the gradient
            method = "L-BFGS-B",
            options = {"maxiter":maxiter, "gtol":gtol,"ftol": ftol},    
            # ftol: The iteration stops when (f^k - f^{k+1})/max{|f^k|,|f^{k+1}|,1} <= ftol; gtol: The iteration will stop when max{|proj g_i | i = 1, ..., n} <= gtol where proj g_i is the i-th component of the projected gradient. 
            callback = callback
        )
    print("-----------")
    print(f"case r = {r}: {stats["calls"]} evaluations, {stats["singular"]} singular")
    print(f"smalles simga_min:",min(stats["sigma_min"]))
    print(res)
    Kopt, Lopt, Bopt, xd0opt = vec_to_w(res.x,N,M)
    Jopt = Kopt - Kopt.T
    Ropt = Lopt @ Lopt.T
    return Jopt, Ropt, Bopt, xd0opt, cost_vec
#----------- check gradient ------------
def J_func(v,r,ydata,v_ref,lam,u,N,M,steps,h,stats):
    cost_current = fun(v,r,ydata,v_ref,lam,u,N,M,steps,h,stats)[0]
    return cost_current
def gradJ_func(v,r,ydata,v_ref,lam,u,N,M,steps,h,stats):
    v_gradient = fun(v,r,ydata,v_ref,lam,u,N,M,steps,h,stats)[1]
    return v_gradient

#-------------------- start settings --------------------
def initialize_for_optimization(N,M,r,fix_seed=10):
    """ start values """
    np.random.seed(fix_seed)
    # # random skew-symmetric matrix J
    # K = np.random.rand(N,N)
    # # matrix L
    # L = 0.1*np.eye(N)
    # # matrix B
    # B = -0.1 + 0.2*np.random.rand(N,M)

    # # initial condition
    # xd0 = -0.1 + 0.2*np.random.rand(r)
    
    #completely random option:
    v_init = -0.5 + 1*np.random.rand(2*N**2+M*N+r)
    K, L, B, xd0 = vec_to_w(v_init,N,M)

    return K, L, B, xd0

def initialize_reference_data(N,M,r,fix_seed=10):
    """ values of our reference system to be identified later """
    np.random.seed(fix_seed)
    # random skew-symmetric matrix J
    A = -1 + 2*np.random.rand(N,N)
    triu = np.triu(A,k=1) 
    JT =  triu - triu.T  

    # random positive semi-definte matrix R
    L = np.triu(-1 + 2*np.random.rand(N,N))
    L[0,0] = 0
    L[1,1] = 0
    RT = (L @ L.T)

    # random matrix B
    BT = np.zeros((N,M))
    BT[:M,:M] = np.diag([4.,2.])
    BT = BT - 0.2 + 0.4*np.random.rand(N,M) 

    # random initial condition
    xd0T = -0.2 + 0.4*np.random.rand(r)
    return JT, RT, BT, xd0T

def add_noise(ydata,delta,fix_seed):
    rng = np.random.default_rng(fix_seed)
    return ydata + delta * np.max(np.abs(ydata)) * rng.standard_normal(ydata.shape)

def initialize_reference_data_RCL(name,fix_seed=0):
    """ 
    load matrices exported from julia:
    using PortHamiltonianBenchmarkSystems, NPZ
    E, J, R, Q, G = setup_DAE1_RCL_LadderNetwork_sparse(ns=32,m=2)
    npzwrite("data.npz", Dict("E" => E, "J" => J, "R" => R, "Q" => Q, "G" => G))
     """
    data = np.load(name)
    E = data["E"]
    J = data["J"]
    R = data["R"]
    B = data["G"]
    Q = data["Q"]
    r = int(E.trace())
    N = E.shape[0]
    if not np.allclose(Q,np.eye(N)) or not np.allclose(E[:r,:r],np.eye(r)) or not np.allclose(E[r:,r:],np.zeros((N-r,N-r))) \
        or not np.allclose(J,-J.T) or not np.allclose(R,R.T) or np.linalg.eigvalsh(R).min()< -1e-10:
        raise ValueError
    if fix_seed > 0:
        np.random.seed(fix_seed)
        xd0T = np.random.rand(r)
    else:
        xd0T = np.zeros(r)
    return J, R, B, xd0T, r, N

def J_func(v,r,ydata,v_ref,lam,u,N,M,steps,h,stats):
    cost_current = fun(v,r,ydata,v_ref,lam,u,N,M,steps,h,stats)[0]
    return cost_current
def gradJ_func(v,r,ydata,v_ref,lam,u,N,M,steps,h,stats):
    v_gradient = fun(v,r,ydata,v_ref,lam,u,N,M,steps,h,stats)[1]
    return v_gradient

#-------------------- input u and u_test (for cross-validation)-------------------- 
def input_u(t_vec,T,steps,M):
    f0 = 3.
    f1 = 20.
    u = np.zeros((M,steps+1))
    u[0,:] = scs.chirp(t_vec, f0, T, f1)
    u[1,:] = np.sin(2. * np.pi * f0 * np.linspace(0,T,steps+1))

    plt.figure()
    plt.plot(t_vec,u[0,:], label="$u_1(t)$")
    plt.plot(t_vec,u[1,:], label="$u_2(t)$")
    plt.legend(loc="upper right")
    plt.xlabel("t")
    plt.ylabel("$u(t)$")
    plt.tight_layout()
    plt.savefig(f"input_u.png", dpi = 300)
    plt.close()

    return u 

def input_u_test(t_vec,T,steps,M):
    u = np.zeros((M,steps+1))
    u[0,:] = scs.square(t_vec,0.1)
    u[1,:] = np.cos(np.pi * np.linspace(0,T,steps+1))

    plt.figure()
    plt.plot(t_vec,u[0,:], label="$u_{test,1}(t)$")
    plt.plot(t_vec,u[1,:], label="$u_{test,2}(t)$")
    plt.legend(loc="upper right")
    plt.xlabel("t")
    plt.ylabel("$u(t)$")
    plt.tight_layout()
    plt.savefig(f"input_u_test.png", dpi = 300)
    plt.close()

    return u

#--------------------
def run_robustness_test(JT,RT,BT,xd0T,rT,J,R,B,xd0,r,u,steps,h):
    N = JT.shape[0]
    _, Rtest_ref, _, _ = solve_forward(JT,RT,BT,xd0T,rT,u,N,steps,h)
    N = J.shape[0]
    _, Rtest_opt, _, _ = solve_forward(J,R,B,xd0,r,u,N,steps,h)
    return Rtest_ref, Rtest_opt
#-------------------- plots
def plot_cost(results,rT,name,variable="r"):
    plt.figure()
    for r, dic in results.items():
        plt.semilogy(dic["cost"], label=f"{variable}={r}")
    plt.xlabel("iteration")
    plt.ylabel(r"$\hat{\mathcal{J}}$")
    plt.legend()
    plt.savefig(f"plot_{name}_cost_r{rT}", dpi=300)
    plt.close()

def plot_results1(t_vec,results,y_ref,R_test_ref,rT,name,variable="r"):
    for i in [0,1]:
        for case in ["y_initial","y_opt"]:
            plt.figure()
            for r, dic in results.items():
                plt.plot(t_vec,dic[f"{case}"][i,:], label=f"{variable}={r}")
            plt.plot(t_vec,y_ref[i,:],'y--', label="$y_{ref}$")
            plt.legend(loc="upper right")
            text = "first" if i==0 else "second"
            plt.ylabel(f"output, {text} component")
            plt.xlabel("t")
            
            plt.savefig(f"plot_{name}_{case}_{i}_r{rT}", dpi = 300)

        plt.figure()
        for r, dic in results.items():
            plt.plot(t_vec,dic["R_test"][i,:], label=f"{variable}={r}")
        plt.plot(t_vec,R_test_ref[i,:],'y--', label="$y_{ref}$")
        plt.legend(loc="upper right")
        text = "first" if i==0 else "second"
        plt.ylabel(f"output, {text} component")
        plt.xlabel("t")
        
        plt.savefig(f"plot_{name}_cross_{i}_r{rT}", dpi = 300)

def plot_results_rcl(t_vec,results,y_ref,R_test_ref,name):
    for i in [0,1]:
        plt.figure()
        for Nr, dic in results.items():
            plt.plot(t_vec,dic["y_opt"][i,:])
        plt.plot(t_vec,y_ref[i,:],'--b')
        text = "first" if i==0 else "second"
        plt.ylabel(f"output, {text} component")
        plt.xlabel("t")
        plt.savefig(f"plot_{name}_y_opt_{i}", dpi = 300)

        plt.figure()
        for Nr, dic in results.items():
            plt.plot(t_vec,dic["R_test"][i,:],label=f"(N,r)={Nr[0]},{Nr[1]}")
        plt.plot(t_vec,R_test_ref[i,:],"--b",label="ref",linewidth=3)
        plt.ylabel(f"output, {text} component")
        plt.xlabel("t")
        plt.legend(loc="lower left",ncol=2)
        plt.savefig(f"plot_{name}_cross_{i}", dpi = 300)


def plot_cross_validation(t_vec,Rtest_opt,Rtest_ref,i,name=None):
    plt.plot(t_vec,Rtest_opt[i,:], label="fitted")
    plt.plot(t_vec,Rtest_ref[i,:],'--', label="reference")
    plt.legend(loc="upper right")
    text = "first" if i==0 else "second"
    plt.ylabel(f"output, {text} component")
    plt.xlabel("t")
    if name:
        plt.savefig(f"plot_{name}", dpi = 300)
    plt.show()

def max_norm(y):
    return np.max(np.abs(y))
def L2_norm(y,h):
    y_square = np.sum(y**2,axis=0)
    value = np.sqrt(np.sum( (y_square[:-1] + y_square[1:] ) / 2) * h)
    return value

def log_results_rcl(results,name,y_ref,R_test_ref,h):
    with open (f"log_{name}_RCL.txt",'w') as f:
        f.write("table: relative errros\n")
        for Nr, dic in results.items():
            rel_erro_start = max_norm(dic["y_initial"] - y_ref) / max_norm(y_ref)
            rel_erro_end = max_norm(dic["y_opt"] - y_ref) / max_norm(y_ref)
        
            f.write(fr"{Nr[0]} & {Nr[1]} & \num{{{dic["cost_last"]:.2e}}}& \num{{{100*rel_erro_start:.0f}}}\% & \num{{{100*rel_erro_end:.2f}}}\% & {dic["time"]:.1f}s \\" +"\n")

        f.write("table: table cross-validation \n")
        for Nr, dic in results.items():
            erro_l2 = L2_norm(dic["R_test"] - R_test_ref,h)
            erro_max = max_norm(dic["R_test"] - R_test_ref)
            f.write(fr"{Nr[0]} & {Nr[1]} & \num{{{erro_l2:.2f}}} & \num{{{erro_max:.2f}}} \\"+"\n")

def num(x):
    return r"\num{" + f"{x:.2e}" + "}"

def create_table(results, y_ref, R_test_ref,rT, h, filename):
    rs = results
    def row(label, values):
        return label + " & " + " & ".join(num(v) for v in values) + r" \\"

    cost_first = [results[r]["cost_first"] for r in rs]
    cost_last  = [results[r]['cost_last'] for r in rs]
    err_first  = [max_norm(results[r]["y_initial"] - y_ref) for r in rs]
    err_last   = [max_norm(results[r]["y_opt"] - y_ref) for r in rs]
    test_L2    = [L2_norm(results[r]["R_test"] - R_test_ref, h) for r in rs]
    test_max   = [max_norm(results[r]["R_test"] - R_test_ref) for r in rs]

    lines = [
        r"number of differential variables $r$ & " + " & ".join(str(r) for r in rs) + r" \\ \hline",
        row(r"cost in first iteration", cost_first),
        row(r"cost in last iteration", cost_last),
        row(r"$\|y - y_{\rm ref}\|_\infty$ in first iteration", err_first),
        row(r"$\|y - y_{\rm ref}\|_\infty$ in last iteration", err_last),
        row(r"$\|y - y_{\rm test}\|_{L^2}$", test_L2),
        row(r"$\|y - y_{\rm test}\|_\infty$", test_max),
    ]
    with open(f"logs_{filename}_r{rT}.txt", "w") as f:
        f.write("\n".join(lines) + "\n")

def log_noisy(results,R_test_ref,h):
    with open("log_noisy.txt",'w') as f:
        for delta, dic in results.items():
            erro_l2 = L2_norm(dic["R_test"] - R_test_ref,h)
            erro_max = max_norm(dic["R_test"] - R_test_ref)
            f.write(fr"{delta} & \num{{{dic["cost_last"]:.2e}}} & \num{{{erro_l2:.2e}}} &\num{{{erro_max:.2e}}} \\"+"\n")