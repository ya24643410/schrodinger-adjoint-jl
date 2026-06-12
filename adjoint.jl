# ===========================================================================
# packages
# ===========================================================================

using LinearAlgebra
using SparseArrays
using KrylovKit
using CairoMakie

# ===========================================================================
# control panel
# ===========================================================================

# grid parameters
const x_min = -1
const x_max = 1
const sampling_points = 101

# optimization parameters
const learning_rate = 10000.0
const max_iters = 20000
const tolerance = 1e-10

target(x) = 5 .+ sin.(pi * x + cos.(3 * pi * x))
#target(x) = exp.(-(x .- 0.3).^2 / 0.05) + exp.(-(x .+ 0.3).^2 / 0.05)

initial_guess_potential(x) = zeros(length(x))

# ===========================================================================
# initialization
# ===========================================================================

# grid
x = collect(range(-1, 1, sampling_points))
pop!(x)
dx = x[2] - x[1]
N = length(x)

# differential operator
D = spdiagm(-1 => ones(N-1), 0 => -2 * ones(N), 1 => ones(N-1))
D[1, N] = 1.0
D[N, 1] = 1.0
D = (-1 / dx^2) * D

# psi0 and normalization
psi0 = target(x)
psi0 = (1 / sqrt((psi0' * psi0))) * psi0

# initial potential
V0 = initial_guess_potential(x)

println("Optimization starts...")
println("--------------------------------------------------")

# ===========================================================================
# schrodinger_adjoint function
# ===========================================================================

function schrodinger_adjoint(psi0, V0)

    psi = nothing

    for iter = 1:max_iters

        # construct A
        A = D + spdiagm(0 => V0)

        # solve eigenvalue problem
        eigenvalues, eigenvectors, info = eigsolve(A, N, 1, :SR, tol=1e-8)
        E = eigenvalues[1]
        psi = real.(eigenvectors[1])

        if sum(psi) < 0
            psi = -psi
        end

        # --- (C) 計算當前誤差 g 與狀態微分 gpsi ---
        gpsi = psi .- psi0
        g = dot(gpsi, gpsi) * dx
        gpsi = gpsi .* (2 * dx)

        if iter % 800 == 1 || iter == max_iters
            println("Iteration $(iter): 誤差 g = $(round(g, digits=6)), 能量 E = $(round(E, digits=4))")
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
        V0 .= V0 .- learning_rate .* gp

    end

    return psi, V0

end

# ===========================================================================
# optimization
# ===========================================================================

psi, V = schrodinger_adjoint(psi0, V0)

println("--------------------------------------------------")
println("Optimization completes")

# ===========================================================================
# visualization
# ===========================================================================

# optimized wave function
fig1 = Figure()
ax1 = Axis(fig1[1, 1])
lines!(ax1, x, psi0)
lines!(ax1, x, psi)

# optimized potential
fig2 = Figure()
ax2 = Axis(fig2[1, 1])
lines!(ax2, x, V)

display(fig1)
display(fig2)

