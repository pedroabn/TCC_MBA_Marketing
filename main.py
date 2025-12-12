# prototipo_pipeline_marketing.py
# Protótipo: ingestão (simulada), limpeza, integração, engenharia de features, clusterização (KMeans),
# perfis de cluster e regras de personalização.
# Requisitos: pandas, numpy, scikit-learn, matplotlib
# Em Colab: !pip install -q scikit-learn pandas matplotlib

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import os

# Configuração
np.random.seed(42)
n_users = 800  # ajuste para performance (ao usar dados reais, carregue CSV em vez de gerar)
output_dir = "prototype_outputs"
os.makedirs(output_dir, exist_ok=True)

# -------------------------
# 1) INGESTÃO (SIMULADA)
# -------------------------
# Se você tiver CSVs reais (ex.: GA4 export, Ads, CRM), substitua esta seção por:
# df_ga4 = pd.read_csv("ga4.csv"); df_ads = pd.read_csv("ads.csv"); df_crm = pd.read_csv("crm.csv")
# e siga a lógica de integração conforme seus identificadores (user_id, email, cookie).

user_id = np.arange(1, n_users + 1)
first_visit = [datetime(2025,1,1) + timedelta(days=int(x)) for x in np.random.exponential(scale=200, size=n_users)]
last_visit = [fv + timedelta(days=int(np.random.exponential(scale=100))) for fv in first_visit]

data = pd.DataFrame({
    "user_id": user_id,
    "first_visit": first_visit,
    "last_visit": last_visit,
    "sessions": np.random.poisson(lam=5, size=n_users),
    "page_views": np.random.poisson(lam=15, size=n_users),
    "time_on_site_seconds": np.abs(np.random.normal(loc=300, scale=150, size=n_users)).astype(int),
    "purchases": np.random.binomial(n=3, p=0.12, size=n_users),
    "revenue": 0.0,
    "source": np.random.choice(["organic", "paid_search", "social", "direct", "referral"], size=n_users, p=[0.35,0.25,0.2,0.15,0.05]),
    "device": np.random.choice(["desktop","mobile","tablet"], size=n_users, p=[0.45,0.5,0.05]),
    "email_open_rate": np.round(np.random.beta(a=2, b=5, size=n_users), 2),
    "crm_score": np.random.randint(1,101,size=n_users)
})

# revenue correlated with purchases, com floor em 0
revenue_vals = data["purchases"] * np.random.normal(loc=50, scale=20, size=n_users)
revenue_vals = np.clip(revenue_vals, a_min=0, a_max=None)
data["revenue"] = revenue_vals.round(2)

# simulate dirty data: missing, duplicates, inconsistent types
for col in ["time_on_site_seconds","email_open_rate","crm_score"]:
    idx = np.random.choice(data.index, size=int(0.03*n_users), replace=False)
    data.loc[idx, col] = np.nan

dup_rows = data.sample(frac=0.01, replace=False)
data = pd.concat([data, dup_rows], ignore_index=True).reset_index(drop=True)

idx_type = np.random.choice(data.index, size=int(0.02*len(data)), replace=False)
data.loc[idx_type, "crm_score"] = data.loc[idx_type, "crm_score"].astype(str)
idx_rev = np.random.choice(data.index, size=int(0.02*len(data)), replace=False)
data.loc[idx_rev, "revenue"] = data.loc[idx_rev, "revenue"].apply(lambda x: f"R${x:.2f}")

data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# save raw ingestion (opcional)
data.to_csv(f"{output_dir}/ingested_raw.csv", index=False)

# -------------------------
# 2) LIMPEZA / TRANSFORMAÇÃO
# -------------------------
def clean_pipeline(df):
    df = df.copy()
    df = df.drop_duplicates()
    # revenue: remover símbolo e converter
    def rev_to_float(x):
        if pd.isna(x):
            return np.nan
        if isinstance(x, str):
            x = x.replace("R$","").replace(",","").strip()
        try:
            return float(x)
        except:
            return np.nan
    df["revenue"] = df["revenue"].apply(rev_to_float)
    df["crm_score"] = pd.to_numeric(df["crm_score"], errors="coerce")
    numeric_cols = ["time_on_site_seconds","email_open_rate","crm_score","revenue"]
    for c in numeric_cols:
        df[c] = df[c].fillna(df[c].median())
    df["sessions"] = df["sessions"].clip(lower=0).astype(int)
    df["page_views"] = df["page_views"].clip(lower=0).astype(int)
    df["purchases"] = df["purchases"].clip(lower=0).astype(int)
    reference_date = datetime(2025, 11, 30)
    df["last_visit_days_ago"] = (reference_date - pd.to_datetime(df["last_visit"])).dt.days
    df["time_on_site_seconds"] = df["time_on_site_seconds"].clip(upper=3600)
    df["pv_per_session"] = (df["page_views"] / df["sessions"]).replace(np.inf, 0).fillna(0).round(2)
    df["engagement_score_raw"] = (df["sessions"] * 0.4 + df["pv_per_session"] * 0.3 + (df["time_on_site_seconds"]/300) * 0.3)
    df["engagement_score"] = (df["engagement_score_raw"] - df["engagement_score_raw"].min()) / (df["engagement_score_raw"].max() - df["engagement_score_raw"].min())
    return df

cleaned = clean_pipeline(data)
cleaned.to_csv(f"{output_dir}/cleaned_data.csv", index=False)

# -------------------------
# 3) INTEGRAÇÃO / AGREGAÇÃO (user-level)
# -------------------------
def prepare_features(df):
    df = df.copy()
    features = df[["user_id","sessions","page_views","time_on_site_seconds","purchases","revenue","email_open_rate","crm_score","last_visit_days_ago","engagement_score","source","device"]]
    agg = features.groupby("user_id").agg({
        "sessions":"sum",
        "page_views":"sum",
        "time_on_site_seconds":"mean",
        "purchases":"sum",
        "revenue":"sum",
        "email_open_rate":"mean",
        "crm_score":"mean",
        "last_visit_days_ago":"min",
        "engagement_score":"mean"
    }).reset_index()
    agg["recency"] = agg["last_visit_days_ago"]
    agg["frequency"] = agg["sessions"]
    agg["monetary"] = agg["revenue"]
    agg = agg.fillna(0)
    return agg

agg = prepare_features(cleaned)
agg.to_csv(f"{output_dir}/aggregated_features.csv", index=False)

# -------------------------
# 4) ESCALONAMENTO E CLUSTERIZAÇÃO
# -------------------------
features_for_clustering = ["recency","frequency","monetary","engagement_score","email_open_rate","crm_score"]
X = agg[features_for_clustering].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# escolher k (silhouette) - testar 2..5
best_k = None
best_score = -1
scores = {}
for k in range(2,6):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    scores[k] = score
    if score > best_score:
        best_score = score
        best_k = k

# treinar com melhor k
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
agg["cluster"] = kmeans.fit_predict(X_scaled)

# perfil de clusters
profile = agg.groupby("cluster").agg({
    "user_id":"count",
    "recency":"mean",
    "frequency":"mean",
    "monetary":"mean",
    "engagement_score":"mean",
    "email_open_rate":"mean",
    "crm_score":"mean"
}).rename(columns={"user_id":"count"}).reset_index()
profile.to_csv(f"{output_dir}/cluster_profile.csv", index=False)

# regras de personalização (exemplo)
def create_personalization_rules(profile_df):
    rules = []
    for _, row in profile_df.iterrows():
        cid = int(row["cluster"])
        rec = row["recency"]
        mon = row["monetary"]
        eng = row["engagement_score"]
        if (mon > profile_df["monetary"].mean()) and (eng > profile_df["engagement_score"].mean()):
            rule = f"Cluster {cid}: High-value & Engaged -> Upsell/Exclusive offers, loyalty program invitations."
        elif (mon <= profile_df["monetary"].mean()) and (eng > profile_df["engagement_score"].mean()):
            rule = f"Cluster {cid}: Engaged but low transactions -> Nurture with content + targeted promos."
        elif rec > profile_df["recency"].mean() and mon < profile_df["monetary"].mean():
            rule = f"Cluster {cid}: Inactive/At-risk -> Reactivation campaign (email + paid social retargeting)."
        else:
            rule = f"Cluster {cid}: Standard -> Generic personalization (abandoned cart, recommendations)."
        rules.append({"cluster":cid, "rule":rule})
    return pd.DataFrame(rules)

rules_df = create_personalization_rules(profile)
rules_df.to_csv(f"{output_dir}/personalization_rules.csv", index=False)
agg.to_csv(f"{output_dir}/clustered_users.csv", index=False)

# -------------------------
# 5) OUTPUTS E GRÁFICOS
# -------------------------
# Silhouette plot para escolha de k
ks = list(scores.keys())
vals = [scores[k] for k in ks]
plt.figure(figsize=(6,4))
plt.plot(ks, vals, marker='o')
plt.title("Silhouette score por k (escolha de clusters)")
plt.xlabel("k clusters")
plt.ylabel("silhouette score")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{output_dir}/silhouette_k.png")
plt.show()

# Print resumo
print("Arquivos gerados em:", output_dir)
for fname in os.listdir(output_dir):
    print("-", fname)

print(f"\nMelhor k selecionado por silhouette: {best_k} (score={best_score:.4f})")
