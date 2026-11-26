set terminal pngcairo size 1200,800 enhanced font "Arial,12"

set datafile separator ","

set output "plots/model_comparison.png"

set title "SVM vs MLP Classification Performance"

set xlabel "Classifier"
set ylabel "Classification Error (%)"

set style data histograms
set style histogram clustered gap 2
set style fill solid 0.85 border -1

set boxwidth 0.9

set yrange [0:*]

set grid ytics
set key outside top center horizontal

plot "data/model_comparison.csv" every ::1 \
    using ($2*100):xtic(1) \
    title "CV Training Error" lc rgb "#4472C4", \
    "" every ::1 using ($3*100) \
    title "CV Validation Error" lc rgb "#ED7D31", \
    "" every ::1 using ($4*100) \
    title "Final Training Error" lc rgb "#70AD47", \
    "" every ::1 using ($5*100) \
    title "Final Testing Error" lc rgb "#C00000"
unset output