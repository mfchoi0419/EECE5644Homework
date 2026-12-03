set terminal pngcairo size 1200,800 enhanced font "Arial,12"

set datafile separator ","

set output "plots/final_gmm_convergence.png"

set title "Optimal Gaussian Mixture Model - EM Convergence"

set xlabel "EM Iteration"

set ylabel "Average Log-Likelihood"

set grid

set key bottom right

plot "data/final_gmm_convergence.csv" every ::1 \
    using 1:2 \
    with linespoints \
    lw 2 pt 7 ps 0.5 \
    lc rgb "blue" \
    title "Average Log-Likelihood"

unset output