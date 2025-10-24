from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from pyclustering.cluster.xmeans import xmeans, splitting_type
from pyclustering.cluster.center_initializer import kmeans_plusplus_initializer
from sklearn.metrics import silhouette_score
from matplotlib.ticker import StrMethodFormatter
import os
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress
HASIL_FOLDER = 'static/hasil'
os.makedirs(HASIL_FOLDER, exist_ok=True)

def classify_mean_std(value, mean, std):
    if value < mean - std:
        return 'Rendah'
    elif value > mean + std:
        return 'Tinggi'
    else:
        return 'Sedang'

app = Flask(__name__)
@app.route('/', methods=['GET', 'POST'])
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['GET', 'POST'])
def analyze():
    global produk_cluster_bulan_dict_full
    file = request.files['excel_file']
    if not file:
        return redirect(url_for('index'))
    
    

    #cleaning data kosong
    df = pd.read_excel(file)
    df.dropna(inplace=True)

    df_display = df.copy()
    file_path = os.path.join(HASIL_FOLDER, "uploaded_data.xlsx")
    df_display.to_excel(file_path, index=False)
    columns_to_format = ['harga (satuan)', 'harga modal', 'Total penjualan', 'Biaya Perawatan', 'Keuntungan']
    for col in columns_to_format:
        df_display[col] = df_display[col].apply(lambda x: f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))
    preview_df = pd.concat([ df_display.head(5),  df_display.tail(5)])
    table_html = preview_df.to_html(classes='table table-bordered table-sm', index=False, border=0, justify='center')


    bulan_mapping = {
        'januari': 'January', 'februari': 'February', 'maret': 'March',
        'april': 'April', 'mei': 'May', 'juni': 'June', 'juli': 'July',
        'agustus': 'August', 'september': 'September', 'oktober': 'October',
        'november': 'November', 'desember': 'December'
    }
    df['Bulan_En'] = df['Bulan'].apply(
    lambda x: 
        f"{bulan_mapping.get(x.strip().split()[0].lower(), '')} {x.strip().split()[1] if len(x.strip().split()) > 1 else '2024'}"
        if isinstance(x, str) and x.strip() else None
    )

    # Konversi ke datetime
    df['Bulan_Date'] = pd.to_datetime(df['Bulan_En'], format='%B %Y', errors='coerce')

    # Ranking bulan
    df['Bulan_Numeric'] = df['Bulan_Date'].rank(method='dense').astype('Int64')

    
    #selection data
    features = df[['Jumlah terjual', 'Total penjualan', 'Keuntungan']]

    #Transformasi data(normalisasi)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    #Xmeans clustering
    kmin = 2
    kmax = 10

    best_score = -1
    best_kmax = None
    best_clusters = None
    best_labels = None

    #Evaluasi Kmax 
    for kmax in range(2, 11):
        initial_centers = kmeans_plusplus_initializer(X_scaled, kmin, random_state=42).initialize()
        xmeans_model = xmeans(
            data=X_scaled,
            initial_centers=initial_centers,
            kmax=kmax,
            splitting_type=splitting_type.BAYESIAN_INFORMATION_CRITERION,
            random_state=42
        )
        xmeans_model.process()
        clusters = xmeans_model.get_clusters()
        
        labels = np.zeros(len(X_scaled))
        for i, cluster in enumerate(clusters):
            for idx in cluster:
                labels[idx] = i
        labels = labels.astype(int)
        
        if len(np.unique(labels)) > 1:
            score = silhouette_score(X_scaled, labels)
            if score > best_score:
                best_score = score
                best_kmax = kmax
                best_labels = labels
                best_clusters = clusters

    # --- Simpan hasil terbaik
    df['Cluster'] = best_labels


    # Group by cluster, produk, bulan
    grouped = df.groupby(['Cluster', 'Nama Produk', 'Bulan']).agg({
        'Jumlah terjual': 'sum',
        'Total penjualan': 'sum',
        'Keuntungan': 'sum'
    }).reset_index()
    
    top_produk_cluster_bulan_dict_preview = {}
    bottom_produk_cluster_bulan_dict_preview = {}
    produk_cluster_bulan_dict_full = {}

    for cluster in grouped['Cluster'].unique():
        top_produk_cluster_bulan_dict_preview[cluster] = []
        bottom_produk_cluster_bulan_dict_preview[cluster] = []
        produk_cluster_bulan_dict_full[cluster] = []

        data_cluster = grouped[grouped['Cluster'] == cluster]

        for produk in data_cluster['Nama Produk'].unique():
            data_produk = data_cluster[data_cluster['Nama Produk'] == produk].copy()

            # Hitung skor gabungan
            max_jual = data_produk['Jumlah terjual'].max()
            max_penjualan = data_produk['Total penjualan'].max()
            max_keuntungan = data_produk['Keuntungan'].max()

            data_produk['Skor'] = (
                (data_produk['Jumlah terjual'] / max_jual if max_jual > 0 else 0) +
                (data_produk['Total penjualan'] / max_penjualan if max_penjualan > 0 else 0) +
                (data_produk['Keuntungan'] / max_keuntungan if max_keuntungan > 0 else 0)
            )

            # Urut berdasarkan skor
            data_sorted_desc = data_produk.sort_values(by='Skor', ascending=False)
            data_sorted_asc = data_produk.sort_values(by='Skor', ascending=True)

            bulan_terbaik = data_sorted_desc.iloc[0]['Bulan']
            jumlah_terbaik = int(data_sorted_desc.iloc[0]['Jumlah terjual'])
            penjualan_terbaik = float(data_sorted_desc.iloc[0]['Total penjualan'])
            keuntungan_terbaik = float(data_sorted_desc.iloc[0]['Keuntungan'])
            daftar_bulan = data_sorted_desc['Bulan'].tolist()

            bulan_terendah = data_sorted_asc.iloc[0]['Bulan']
            jumlah_terjual_terendah = int(data_sorted_asc.iloc[0]['Jumlah terjual'])
            total_penjualan_terendah = float(data_sorted_asc.iloc[0]['Total penjualan'])
            keuntungan_terendah = float(data_sorted_asc.iloc[0]['Keuntungan'])

            produk_info = {
                'produk': produk,
                'bulan_terurut': daftar_bulan,
                'bulan_terbaik': bulan_terbaik,
                'jumlah_terjual_terbaik': jumlah_terbaik,
                'total_penjualan_terbaik': round(penjualan_terbaik, 2),
                'keuntungan_terbaik': round(keuntungan_terbaik, 2),
                'bulan_terendah': bulan_terendah,
                'jumlah_terjual_terendah': jumlah_terjual_terendah,
                'total_penjualan_terendah': round(total_penjualan_terendah, 2),
                'keuntungan_terendah': round(keuntungan_terendah, 2)
            }

            produk_cluster_bulan_dict_full[cluster].append(produk_info)

        # Top 5 produk unggulan berdasarkan 3 metrik
        top_produk_cluster_bulan_dict_preview[cluster] = sorted(
            produk_cluster_bulan_dict_full[cluster],
            key=lambda x: (
                x['keuntungan_terbaik'],
                x['jumlah_terjual_terbaik'],
                x['total_penjualan_terbaik']
            ),
            reverse=True
        )[:5]

        # Bottom 5 produk dengan performansi terendah
        bottom_produk_cluster_bulan_dict_preview[cluster] = sorted(
            produk_cluster_bulan_dict_full[cluster],
            key=lambda x: (
                x['keuntungan_terendah'],
                x['jumlah_terjual_terendah'],
                x['total_penjualan_terendah']
            )
        )[:5]

    # Ringkasan per cluster
    cluster_summary = df.groupby('Cluster').agg({
        'Jumlah terjual': ['mean', 'sum'],
        'Total penjualan': ['mean', 'sum'],
        'Keuntungan': ['mean', 'sum'],
    })
    cluster_summary.columns = ['_'.join(col).strip() for col in cluster_summary.columns.values]

    interpretasi_cluster = {}

    # Threshold dinamis (quantile) untuk menentukan skala
    sales_mean = df['Jumlah terjual'].mean()
    sales_std = df['Jumlah terjual'].std()

    profit_mean = df['Keuntungan'].mean()
    profit_std = df['Keuntungan'].std()

    # Label bulan unik dalam urutan numerik
    bulan_labels = df.sort_values('Bulan_Date')['Bulan'].drop_duplicates().tolist()

    for cluster_id in cluster_summary.index:
        cluster_data = df[df['Cluster'] == cluster_id]

        # 1. Jumlah data per cluster
        jumlah_data = len(cluster_data)

        # 2. Dominasi Jenis Ikan & Komposisi
        jenis_sum = cluster_data.groupby('Jenis Ikan')['Jumlah terjual'].sum().sort_values(ascending=False)
        jenis_share = (jenis_sum / jenis_sum.sum() * 100).round(2)

        top_jenis = jenis_share.index[0]
        top_share = jenis_share.iloc[0]
        komposisi = ", ".join([
            f"{ikan} ({share}%)"
            for ikan, share in jenis_share.items()
            if ikan != top_jenis
        ])

        # 3. Puncak Penjualan & Keuntungan
        
        bulan_sales = cluster_data.groupby('Bulan_Numeric')['Jumlah terjual'].sum()
        bulan_profit = cluster_data.groupby('Bulan_Numeric')['Keuntungan'].sum()

        peak_bulan_sales = bulan_sales.idxmax()
        peak_bulan_profit = bulan_profit.idxmax()

        # 4. Pola Penjualan
        coef_var_sales = bulan_sales.std() / bulan_sales.mean()
        pola_penjualan = "Musiman" if coef_var_sales >= 0.3 else "Stabil"

        # 5. Skala Penjualan & Keuntungan
        avg_sales = cluster_data['Jumlah terjual'].mean()
        avg_profit = cluster_data['Keuntungan'].mean()
        
        sales_scale = classify_mean_std(avg_sales, sales_mean, sales_std)
        profit_scale = classify_mean_std(avg_profit, profit_mean, profit_std)

        # 6. Strategi (14 kombinasi: skala penjualan x skala keuntungan x pola penjualan)
        strategi_map = {
            ("Rendah", "Rendah", "Musiman"): "Penjualan dan keuntungan rendah kemungkinan karena produk kurang tren dan hanya dicari pada musim tertentu.",
            ("Rendah", "Rendah", "Stabil"): "Penjualan dan keuntungan rendah kemungkinan karena minat pembeli rendah dan persaingan ketat. Stabil karena tetap ada pembeli meski sedikit.",
            ("Rendah", "Tinggi", "Musiman"): "Penjualan sedikit tetapi keuntungan tinggi kemungkinan karena produk premium atau sulit dirawat sehingga hanya dicari di waktu tertentu.",
            ("Rendah", "Tinggi", "Stabil"): "Penjualan sedikit tetapi keuntungan tinggi kemungkinan karena pasar terbatas atau produk eksklusif. Stabil karena ada pembeli tetap.",
            ("Sedang", "Rendah", "Musiman"): "Penjualan sedang kemungkinan karena permintaan naik di momen tertentu, tetapi keuntungan rendah karena harga murah atau biaya tinggi.",
            ("Sedang", "Rendah", "Stabil"): "Penjualan stabil di level sedang tetapi keuntungan rendah kemungkinan karena harga rendah atau biaya besar. Stabil karena ada pembeli rutin. ",
            ("Sedang", "Sedang", "Musiman"): "Penjualan dan keuntungan sedang kemungkinan karena produk cukup diminati, tapi lonjakan hanya terjadi di musim tertentu seperti liburan atau akhir tahun.",
            ("Sedang", "Sedang", "Stabil"): "Penjualan dan keuntungan stabil di level sedang kemungkinan karena produk diminati tapi bukan produk unggulan.",
            ("Sedang", "Tinggi", "Musiman"): "Penjualan sedang tapi keuntungan tinggi kemungkinan karena produk premium yang dicari di waktu tertentu seperti hari raya.",
            ("Sedang", "Tinggi", "Stabil"): "Penjualan sedang dan keuntungan tinggi kemungkinan karena produk premium dengan pembeli tetap.",
            ("Tinggi", "Rendah", "Musiman"): "Penjualan tinggi tapi keuntungan rendah kemungkinan karena harga murah atau biaya tinggi. Pola musiman terlihat dari lonjakan penjualan di waktu tertentu.",
            ("Tinggi", "Rendah", "Stabil"): "Penjualan tinggi dan stabil tapi keuntungan rendah kemungkinan karena produk populer dengan margin tipis.",
            ("Tinggi", "Sedang", "Musiman"): "Penjualan tinggi dan keuntungan sedang kemungkinan karena produk populer di musim tertentu seperti liburan panjang.",
            ("Tinggi", "Sedang", "Stabil"): "Penjualan tinggi dan stabil dengan keuntungan sedang kemungkinan karena produk selalu dicari dan laku cepat.",
            ("Tinggi", "Tinggi", "Musiman"): "Penjualan dan keuntungan tinggi kemungkinan karena produk unggulan yang laris di momen spesial seperti lebaran atau tahun baru.",
            ("Tinggi", "Tinggi", "Stabil"): "Penjualan dan keuntungan tinggi secara stabil kemungkinan karena produk best-seller yang selalu dicari pembeli."
        }




        strategi = strategi_map.get((sales_scale, profit_scale, pola_penjualan), "Perlu evaluasi data untuk strategi yang sesuai.")

        # 7. Simpan interpretasi lengkap
        interpretasi_cluster[cluster_id] = {
            'Cluster': cluster_id,
            'Jumlah Data': jumlah_data,
            'Rata-rata Jumlah Terjual': round(cluster_summary.loc[cluster_id, 'Jumlah terjual_mean'], 2),
            'Rata-rata Total Penjualan': round(cluster_summary.loc[cluster_id, 'Total penjualan_mean'], 2),
            'Rata-rata Keuntungan': round(cluster_summary.loc[cluster_id, 'Keuntungan_mean'], 2),
            'Bulan Terbaik (Penjualan)': bulan_labels[int(peak_bulan_sales)-1],
            'Bulan Puncak Keuntungan': bulan_labels[int(peak_bulan_profit)-1],
            'Jenis Ikan Dominan': top_jenis,
            'Top Share (%)': round(top_share, 2),
            'Komposisi Jenis Ikan': komposisi,
            'Pola Penjualan': pola_penjualan,
            'Skala Penjualan': sales_scale,
            'Skala Keuntungan': profit_scale,
            'Strategi': strategi
        }


    # Simpan plot 3D
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    clusters = df['Cluster'].unique()
    colors = [plt.cm.tab10(i % 10) for i in range(len(clusters))]

    for cluster, color in zip(clusters, colors):
        subset = df[df['Cluster'] == cluster]
        ax.scatter(
            subset['Bulan_Numeric'],
            subset['Jumlah terjual'],
            subset['Keuntungan'],
            color=color,
            label=f"Cluster {cluster}",
            s=60,
            alpha=0.8,
            edgecolor='k'
        )

    bulan_labels = df.sort_values('Bulan_Date')['Bulan'].drop_duplicates().tolist()
    ax.set_xticks(range(0, len(bulan_labels)))
    ax.set_xticklabels(bulan_labels, rotation=45) 
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Jumlah Terjual (unit)")
    ax.set_zlabel("Keuntungan (Rp)")

    # ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.zaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))

    ax.tick_params(axis='both', labelsize=9)
    ax.tick_params(axis='z', labelsize=9)

    ax.set_title("Visualisasi 3D Sebaran Produk Berdasarkan Penjualan & Keuntungan", fontsize=13, pad=20)
    ax.legend(title="Cluster", loc='best')
    ax.grid(True, linestyle='--', alpha=0.4)

    plot_path = os.path.join(HASIL_FOLDER, "sebaran_3d.png")
    plt.savefig(plot_path, dpi=300)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.close()


    # Ambil label bulan
    # Label bulan
    bulan_labels = df.sort_values('Bulan_Date')['Bulan'].drop_duplicates().tolist()

# Buat palette warna otomatis berdasarkan semua jenis ikan unik
    jenis_unik = df['Jenis Ikan'].unique()
    palette_warna = dict(zip(jenis_unik, sns.color_palette("Set2", n_colors=len(jenis_unik))))

    # Buat FacetGrid berdasarkan Cluster
    g = sns.FacetGrid(df, col='Cluster', col_wrap=2, height=5, sharey=True)

    # Plot bar per cluster
    g.map_dataframe(
        sns.barplot,
        x='Bulan',
        y='Jumlah terjual',
        hue='Jenis Ikan',
        estimator=np.sum,
        errorbar=None,
        palette=palette_warna
    )

    # Ambil legend dari salah satu subplot
    handles, labels = g.axes[0].get_legend_handles_labels()

    # Hapus legend per subplot (jika muncul)
    if g._legend:
        g._legend.remove()

    # Tambahkan legend global di atas tengah
    g.fig.legend(
        handles,
        labels,
        title='Jenis Ikan',
        loc='upper center',
        bbox_to_anchor=(0.5, 1.05),
        ncol=3,
        frameon=False
    )

    # Sesuaikan label bulan
    for ax in g.axes.flat:
        ax.set_xticks(range(len(bulan_labels)))
        ax.set_xticklabels(bulan_labels, rotation=45)

    # Pastikan layout tidak bertabrakan
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Simpan gambar
    plot_bar = os.path.join(HASIL_FOLDER, "bar_bulanan.png")
    plt.savefig(plot_bar, dpi=300,  bbox_inches='tight')
    plt.close()



    return render_template('hasil.html',
        top_produk_cluster_bulan=top_produk_cluster_bulan_dict_preview,
        bottom_produk_cluster_bulan=bottom_produk_cluster_bulan_dict_preview,
        produk_cluster_bulan_full=produk_cluster_bulan_dict_full,
        bulan_terbaik=bulan_terbaik,
        plot_path=plot_path,
        interpretasi_cluster=interpretasi_cluster,
        plot_bar=plot_bar,
        tables=[table_html]
    )

@app.route("/cluster/<int:cluster_id>")
def detail_produk_cluster(cluster_id):
    produk_lengkap = produk_cluster_bulan_dict_full.get(cluster_id, [])
    return render_template("detail_produk.html", cluster_id=cluster_id, produk_list=produk_lengkap)

@app.route('/full_data')
def full_data():
    df = pd.read_excel(os.path.join(HASIL_FOLDER, "uploaded_data.xlsx"))
    table_html = df.to_html(classes='table table-bordered table-sm', index=False, border=0, justify='center')
    return render_template('full_data.html', table=table_html)



if __name__ == '__main__':
    app.run(debug=True)
