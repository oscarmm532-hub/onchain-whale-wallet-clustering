# On-Chain EVM Wallet Behavioral Analytics & Clustering

An on-chain blockchain intelligence pipeline built with **Python**, **Scikit-Learn**, **Pandas**, and **Matplotlib** that extracts EVM wallet transactional telemetry (transaction size, gas priority bidding, protocol diversity, DEX swap ratio, and holding duration) and applies **log-scaled K-Means clustering** with **PCA dimensionality reduction** to segment **MEV Arbitrage Bots**, **Institutional Whales**, **DeFi Yield Farmers**, and **Retail Traders**.

## On-Chain Intelligence Architecture
```mermaid
flowchart LR
    A[EVM Wallet Telemetry<br/>ETH Volume • Priority Gas • DEX Ratio] --> B[Log1p Skew Normalization<br/>& StandardScaler Preprocessing]
    B --> C[Unsupervised K-Means (k=4)<br/>Silhouette Validation & Centroid Labeling]
    C --> D[PCA Latent Space Projection<br/>2D Behavioral Separation]
    D --> E[On-Chain Entity Report<br/>MEV Bots • Whales • Farmers • Retail]
```

## On-Chain Entity Clustering Report
![On-Chain Wallet Clusters](onchain_wallet_clusters.png)

## Project Structure
* `src/onchain_clustering.py` — Simulates 2,400 EVM wallet behavioral profiles across distinct on-chain archetypes, applies log-transformation and standardization, fits K-Means clustering with automated semantic centroid labeling, projects clusters onto Principal Components, and exports `onchain_wallet_clusters.png`.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Heavy-Tail Log Normalization:** Applies $\log(1 + x)$ scaling to right-skewed blockchain metrics (ETH transfer size, daily transaction cadence, priority gas fees in Gwei, and holding periods) prior to Euclidean clustering.
* **Automated Semantic Entity Attribution:** Maps raw cluster centroids directly to domain archetypes (**MEV Bots** via extreme priority gas and zero hold time, **Institutional Whales** via large capital transfers and low velocity, **DeFi Yield Farmers** via multi-contract interactions).
* **Latent Space & Gas-Capital Verification:** Validates cluster separability via Silhouette scoring alongside 2D PCA projections and log-log gas bidding intensity maps.

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/onchain-whale-wallet-clustering.git](https://github.com/oscarmm532-hub/onchain-whale-wallet-clustering.git)
cd onchain-whale-wallet-clustering
pip install -r requirements.txt
python src/onchain_clustering.py
```
<img width="530" height="208" alt="image" src="https://github.com/user-attachments/assets/a28dd9c2-cb3f-4d66-bb99-17b12d12b71e" />
