# ===========================================================================
# packages
# ===========================================================================

using LinearAlgebra
using SparseArrays
using KrylovKit
#using CairoMakie
using GLMakie

# ===========================================================================
# control panel
# ===========================================================================

# grid parameters
const x_min = -1
const x_max = 1
const sampling_points = 101

# optimization parameters
const learning_rate = 10000.0
const max_iters = 200001
const tolerance = 1e-10






# ===========================================================================
# initialization
# ===========================================================================

# grid
x = collect(range(-1, 1, sampling_points))
pop!(x)
dx = x[2] - x[1]
N = length(x)
const W = [abs(i+0.5) < 0.25 ? 20000000 : 1 for i in x]

# differential operator
D = spdiagm(-1 => ones(N-1), 0 => -2 * ones(N), 1 => ones(N-1))
D[1, N] = 1.0
D[N, 1] = 1.0
D = (-1 / dx^2) * D

# target (psi0)
psi0 = 4 .+ sin.(pi * x + cos.(3 * pi * x))
#psi0 = exp.(-(x .- 0.3).^2 / 0.05) + exp.(-(x .+ 0.3).^2 / 0.05)

# normalization
psi0 = (1 / sqrt((psi0' * psi0))) * psi0

# initial potential
V = zeros(N)
V_obs = Observable(zeros(N))

# output
final_psi = nothing
final_psi_obs = Observable(zeros(N))

println("Optimization starts...")
println("--------------------------------------------------")

# ===========================================================================
# visualization
# ===========================================================================

fig = Figure()

# optimized wave function
ax1 = Axis(fig[1, 1])
lines!(ax1, x, psi0)
lines!(ax1, x, final_psi_obs)

# optimized potential
ax2 = Axis(fig[1, 2], limits = (-1, 1, -100, 70))
lines!(ax2, x, V_obs)

display(fig)

# ===========================================================================
# optimization loop
# ===========================================================================

for iter = 1:max_iters

    # global variables
    global V
    global final_psi
    global W
    
    # construct A
    A = D + spdiagm(0 => V)
    
    # solve eigenvalue problem
    #0000000000000000000000000000000000
    eigenvalues, eigenvectors, info = eigsolve(A, N, 1, :SR, tol=1e-8)
    #0000000000000000000000000000000000
    E = eigenvalues[1]
    psi = real.(eigenvectors[1])

    if sum(psi) < 0
        psi = -psi
    end
    final_psi = copy(psi)
    
    # --- (C) 計算當前誤差 g 與狀態微分 gpsi ---
    gpsi = psi .- psi0
    g = dot(gpsi, gpsi) * dx
    #g = sum(W .* (gpsi.^2)) * dx
    gpsi = gpsi .* (2 * dx)
    
    if iter % 200 == 1 || iter == max_iters
        println("Iteration $(iter): 誤差 g = $(round(g, digits=6)), 能量 E = $(round(E, digits=4))")
        final_psi_obs[] = final_psi
        V_obs[] = V
    end
    
    if g < tolerance
        println("【成功收斂】在第 $(iter) 代達到目標誤差！")
        break
    end
    
    # --- (D) 伴隨方程求解 (Adjoint Solver) ---
    P = y -> y .- psi .* dot(psi, y)
    
    # 這裡減法是獨立的 A - ...，使用圓括號 ( )
    A_shifted = A - spdiagm(0 => fill(E, N))
    rhs = P(gpsi)
    
    # 使用 KrylovKit 標準的 linsolve 呼叫方式
    # tol 設定收斂精度
    lambda, info_linsolve = linsolve(A_shifted, rhs; tol=1e-6)
    lambda = P(lambda)
    
    # --- (E) 計算梯度 gp ---
    gp = -real.(conj.(lambda) .* psi)
    
    # --- (F) 更新設計參數 V (原地更新，避免變數衝突) ---
    V .= V .- learning_rate .* gp
end

println("--------------------------------------------------")
println("優化完成！")
