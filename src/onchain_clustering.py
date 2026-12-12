import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def generate_evm_wallet_telemetry(n_wallets: int = 2400, seed: int = 42) -> pd.DataFrame:
  """Simula telemetría transaccional EVM de 4 arquetipos de billeteras on-chain."""
  rng = np.random.default_rng(seed)

  # Proporciones: Retail (52%), DeFi Yield Farmers (26%), Institutional Whales (14%), MEV Bots (8%)
  counts = [
      int(n_wallets * 0.52),
      int(n_wallets * 0.26),
      int(n_wallets * 0.14),
      n_wallets - int(n_wallets * 0.52) - int(n_wallets * 0.26) - int(n_wallets * 0.14),
  ]

  records = []

  # 1. Retail Traders
  k = counts[0]
  records.append(
      pd.DataFrame({
          "avg_tx_eth": rng.lognormal(mean=-1.2, sigma=0.65, size=k),
          "tx_per_day": rng.lognormal(mean=0.2, sigma=0.55, size=k),
          "priority_fee_gwei": rng.normal(2.2, 0.6, size=k).clip(0.5, 8.0),
          "unique_contracts": rng.poisson(4, size=k) + 1,
          "dex_swap_ratio": rng.beta(3.0, 4.0, size=k),
          "hold_duration_days": rng.lognormal(mean=2.8, sigma=0.7, size=k),
      })
  )

  # 2. DeFi Yield Farmers / Liquidity Providers
  k = counts[1]
  records.append(
      pd.DataFrame({
          "avg_tx_eth": rng.lognormal(mean=1.4, sigma=0.55, size=k),
          "tx_per_day": rng.lognormal(mean=1.1, sigma=0.45, size=k),
          "priority_fee_gwei": rng.normal(4.5, 1.1, size=k).clip(1.0, 15.0),
          "unique_contracts": rng.poisson(14, size=k) + 4,
          "dex_swap_ratio": rng.beta(5.0, 2.5, size=k),
          "hold_duration_days": rng.lognormal(mean=3.4, sigma=0.5, size=k),
      })
  )

  # 3. Institutional Whales (alto capital, baja frecuencia, largo plazo)
  k = counts[2]
  records.append(
      pd.DataFrame({
          "avg_tx_eth": rng.lognormal(mean=4.8, sigma=0.6, size=k),
          "tx_per_day": rng.lognormal(mean=-0.7, sigma=0.45, size=k),
          "priority_fee_gwei": rng.normal(6.5, 1.8, size=k).clip(1.5, 25.0),
          "unique_contracts": rng.poisson(6, size=k) + 2,
          "dex_swap_ratio": rng.beta(2.0, 5.0, size=k),
          "hold_duration_days": rng.lognormal(mean=4.9, sigma=0.45, size=k),
      })
  )

  # 4. MEV Arbitrage / Sandwich Bots (altísima frecuencia, gas extremo, retención ~0)
  k = counts[3]
  records.append(
      pd.DataFrame({
          "avg_tx_eth": rng.lognormal(mean=2.3, sigma=0.5, size=k),
          "tx_per_day": rng.lognormal(mean=4.6, sigma=0.4, size=k),
          "priority_fee_gwei": rng.normal(42.0, 9.5, size=k).clip(18.0, 110.0),
          "unique_contracts": rng.poisson(22, size=k) + 8,
          "dex_swap_ratio": rng.beta(8.5, 1.5, size=k),
          "hold_duration_days": rng.exponential(0.15, size=k).clip(0.01, 1.5),
      })
  )

  df = pd.concat(records, ignore_index=True)
  df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
  df["wallet_address"] = [
      f"0x{rng.integers(0, 16**10):010x}...{rng.integers(0, 16**4):04x}"
      for _ in range(len(df))
  ]
  return df


def run_onchain_wallet_clustering():
  df = generate_evm_wallet_telemetry()

  feature_cols = [
      "avg_tx_eth",
      "tx_per_day",
      "priority_fee_gwei",
      "unique_contracts",
      "dex_swap_ratio",
      "hold_duration_days",
  ]

  # Transformación logarítmica sobre variables asimétricas antes de estandarizar
  X_raw = df[feature_cols].copy()
  for col in ["avg_tx_eth", "tx_per_day", "priority_fee_gwei", "hold_duration_days"]:
    X_raw[col] = np.log1p(X_raw[col])

  scaler = StandardScaler()
  X_scaled = scaler.fit_transform(X_raw)

  kmeans = KMeans(n_clusters=4, n_init=25, random_state=42)
  df["cluster_id"] = kmeans.fit_predict(X_scaled)
  sil_score = float(silhouette_score(X_scaled, df["cluster_id"]))

  # Etiquetado semántico automático de clusters según centroides
  summary = df.groupby("cluster_id")[feature_cols].mean()
  mev_id = int(summary["priority_fee_gwei"].idxmax())
  remaining = [c for c in summary.index if c != mev_id]
  whale_id = int(summary.loc[remaining, "avg_tx_eth"].idxmax())
  remaining = [c for c in remaining if c != whale_id]
  farmer_id = int(summary.loc[remaining, "unique_contracts"].idxmax())
  retail_id = int([c for c in remaining if c != farmer_id][0])

  label_map = {
      mev_id: "MEV Arbitrage Bots",
      whale_id: "Institutional Whales",
      farmer_id: "DeFi Yield Farmers",
      retail_id: "Retail Traders",
  }
  df["entity_archetype"] = df["cluster_id"].map(label_map)

  # Proyección PCA 2D para visualización de separación de arquetipos
  pca = PCA(n_components=2, random_state=42)
  coords = pca.fit_transform(X_scaled)
  df["pca_1"] = coords[:, 0]
  df["pca_2"] = coords[:, 1]
  var_exp = pca.explained_variance_ratio_ * 100.0

  profile_table = (
      df.groupby("entity_archetype")
      .agg(
          wallets=("wallet_address", "count"),
          mean_tx_eth=("avg_tx_eth", "mean"),
          mean_tx_day=("tx_per_day", "mean"),
          mean_gas_gwei=("priority_fee_gwei", "mean"),
          mean_protocols=("unique_contracts", "mean"),
          mean_hold_days=("hold_duration_days", "mean"),
      )
      .round(2)
      .reset_index()
  )

  print("=== On-Chain EVM Wallet Behavioral Clustering Report ===")
  print(f"Analyzed Wallets: {len(df):,} | Silhouette Score (k=4): {sil_score:.3f}")
  print(f"PCA Variance Explained: PC1={var_exp[0]:.1f}%, PC2={var_exp[1]:.1f}%\n")
  print(profile_table.to_string(index=False))

  # Gráfico doble: Proyección PCA de clusters + Perfil de Gas vs. Volumen ETH
  fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=150)

  palette = {
      "Retail Traders": "#64748b",
      "DeFi Yield Farmers": "#2563eb",
      "Institutional Whales": "#16a34a",
      "MEV Arbitrage Bots": "#dc2626",
  }

  for archetype, color in palette.items():
    sub = df[df["entity_archetype"] == archetype]
    axes[0].scatter(
        sub["pca_1"],
        sub["pca_2"],
        label=f"{archetype} (n={len(sub)})",
        color=color,
        alpha=0.62,
        s=22,
        edgecolors="none",
    )

  axes[0].set_xlabel(f"Principal Component 1 ({var_exp[0]:.1f}% Variance)")
  axes[0].set_ylabel(f"Principal Component 2 ({var_exp[1]:.1f}% Variance)")
  axes[0].set_title(
      f"1. EVM Wallet Behavioral Latent Space (Silhouette = {sil_score:.2f})",
      fontsize=10.8,
      fontweight="bold",
  )
  axes[0].grid(True, linestyle="--", alpha=0.35)
  axes[0].legend(fontsize=8.5, framealpha=0.92)

  for archetype, color in palette.items():
    sub = df[df["entity_archetype"] == archetype]
    axes[1].scatter(
        sub["avg_tx_eth"],
        sub["priority_fee_gwei"],
        label=archetype,
        color=color,
        alpha=0.62,
        s=22,
        edgecolors="none",
    )

  axes[1].set_xscale("log")
  axes[1].set_yscale("log")
  axes[1].set_xlabel("Mean Transaction Size (ETH — Log Scale)")
  axes[1].set_ylabel("Priority Gas Fee (Gwei — Log Scale)")
  axes[1].set_title(
      "2. Gas Bidding Intensity vs. Capital Size by Archetype",
      fontsize=10.8,
      fontweight="bold",
  )
  axes[1].grid(True, which="both", linestyle="--", alpha=0.3)
  axes[1].legend(fontsize=8.5, framealpha=0.92)

  plt.tight_layout()
  plt.savefig("onchain_wallet_clusters.png")
  print("\nOn-chain wallet clustering report saved as: onchain_wallet_clusters.png")


if __name__ == "__main__":
  run_onchain_wallet_clustering()
