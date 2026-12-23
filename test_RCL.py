from helper_functions import *
import time

T = 1.
steps = 1000
h = T / steps
t_vec = np.linspace(0, T, steps + 1) # t_0,t_1,...,t_steps
M = 2
u = input_u(t_vec,T,steps,M)
u_test = input_u_test(t_vec,T,steps,M)
fix_seed = 40

# reference (test) system 
JT, RT, BT, xd0T, rT, NT = initialize_reference_data_RCL("phs_benchmark_rcl_ns32.npz",fix_seed)
x_ref, y_ref, _, _ = solve_forward(JT,RT,BT,xd0T,rT,u,NT,steps,h)
_, R_test_ref, _, _ = solve_forward(JT,RT,BT,xd0T,rT,u_test,NT,steps,h) # cross validation


results = {}
maxGradSteps = 600

for N in [100,50,20]:
    for z in [1,0.9,0.6,0.3]:
        r = int(N*z)
        np.random.seed(fix_seed)
        v_init = -1 + 2*np.random.rand(2*N**2+M*N+r)
        K, L, B, xd0 = vec_to_w(v_init,N,M)
        J = K - K.T 
        R = L @ L.T
        _, y_initial, _, _ = solve_forward(J,R,B,xd0,r,u,N,steps,h)
    
        start = time.perf_counter()
        Jopt, Ropt, Bopt, xd0opt, cost_vec = run_minimize(v_init,r,y_ref,u,N,M,steps,h,maxGradSteps,flag_sigma=True,v_ref=None,lam=0,gtol=0,ftol=0)
        end = time.perf_counter()
        CPU_time = end - start
        print(f"CPU time:{CPU_time}s")
        print("_____")
        _, y_opt, _, _ = solve_forward(Jopt,Ropt,Bopt,xd0opt,r,u,N,steps,h)
        _, R_test_opt, _, _ = solve_forward(Jopt,Ropt,Bopt,xd0opt,r,u_test,N,steps,h)

        results[(N,r)] = {
            "cost": cost_vec,
            "y_opt": y_opt,
            "y_initial": y_initial,
            "R_test": R_test_opt,
            "time": CPU_time,
            "cost_first": cost_vec[0],
            "cost_last": cost_vec[-1],
        }

filename = "ex3"

plot_cost(results,"RCL",filename)
plot_results_rcl(t_vec,results,y_ref,R_test_ref,filename)
log_results_rcl(results,filename,y_ref,R_test_ref,h)