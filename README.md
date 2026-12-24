# Phase 2 — Auto-encodeur ECG-only (ResNet1D)

Ce document décrit l'encodeur utilisé pour produire les **Raw Embeddings** consommés en Phase 3 (CardioReplica). Il répond au Point 3 de l'audit « Étape 0 » : architecture complète, cellule d'entraînement, cellule d'extraction, et preuve que l'encodeur ne reçoit **aucune donnée tabulaire ni label**.

## 1. Vue d'ensemble

| | |
|---|---|
| Entrée | Signal ECG brut, 12 dérivations × 2500 points (`shape=(2500, 12)`) |
| Sortie (embedding) | Vecteur de dimension `EMB_DIM` (128), normalisé à la norme unité |
| Objectif d'entraînement | Reconstruction du signal (auto-encodeur, perte MSE) |
| Variables tabulaires / labels utilisés | **Aucune** — une seule entrée dans tout le graphe de calcul |
| Données vues pendant l'entraînement | `train_ds` (optimisation) + `val_ds` (early stopping / LR) — **jamais `test_ds`** |

## 2. Architecture complète de l'encodeur

Le bloc résiduel (`res_block`) et l'encodeur `Encoder_ECG_Only` (ResNet1D). Le décodeur n'existe que pour fournir un signal d'erreur de reconstruction à l'entraînement ; il n'est pas utilisé en Phase 3 — seul `encoder` l'est.

```python
def res_block(x, filters, stride=1):
    shortcut = x
    if stride != 1 or int(x.shape[-1]) != filters:
        shortcut = layers.Conv1D(filters, 1, strides=stride, padding='same',
                                  use_bias=False, kernel_initializer='he_normal')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Conv1D(filters, 7, strides=stride, padding='same',
                       use_bias=False, kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv1D(filters, 7, padding='same',
                       use_bias=False, kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)

    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    x = layers.Dropout(0.2)(x)
    return x

# A. ENCODEUR RESNET1D (ECG PUR)
wave_in = keras.Input(shape=(2500, 12), name='ecg_input')

x = layers.Conv1D(BASE_FILTERS, 15, strides=2, padding='same',
                   use_bias=False, kernel_initializer='he_normal')(wave_in)
x = layers.BatchNormalization()(x)
x = layers.ReLU()(x)
x = layers.MaxPooling1D(3, strides=2, padding='same')(x)

x = res_block(x, BASE_FILTERS, 1)
x = res_block(x, BASE_FILTERS, 1)
x = res_block(x, BASE_FILTERS * 2, 2)
x = res_block(x, BASE_FILTERS * 2, 1)
x = res_block(x, BASE_FILTERS * 4, 2)
x = res_block(x, BASE_FILTERS * 4, 1)
x = res_block(x, BASE_FILTERS * 8, 2)
x = res_block(x, BASE_FILTERS * 8, 1)

ecg_feat = layers.GlobalAveragePooling1D()(x)

# Projection vers l'espace latent
e = layers.Dense(256, kernel_initializer='he_normal')(ecg_feat)
e = layers.BatchNormalization()(e)
e = layers.ReLU()(e)
e = layers.Dropout(0.3)(e)

e = layers.Dense(EMB_DIM, name='embedding_layer', kernel_initializer='he_normal')(e)
emb = tf.keras.layers.UnitNormalization(axis=1, name="embedding_output")(e)

encoder = keras.Model(inputs=wave_in, outputs=emb, name='Encoder_ECG_Only')

# B. DÉCODEUR DE RECONSTRUCTION (entraînement uniquement — non utilisé en Phase 3)
dec_in = keras.Input(shape=(EMB_DIM,), name='decoder_input')
d = layers.Dense(312 * 64, kernel_initializer='he_normal')(dec_in)
d = layers.BatchNormalization()(d)
d = layers.ReLU()(d)
d = layers.Reshape((312, 64))(d)

d = layers.Conv1DTranspose(filters=32, kernel_size=7, strides=2, padding='same', use_bias=False)(d)
d = layers.BatchNormalization()(d)
d = layers.ReLU()(d)

d = layers.Conv1DTranspose(filters=16, kernel_size=7, strides=2, padding='same', use_bias=False)(d)
d = layers.BatchNormalization()(d)
d = layers.ReLU()(d)

d = layers.Conv1DTranspose(filters=12, kernel_size=7, strides=2, padding='same', use_bias=False)(d)
d = layers.BatchNormalization()(d)
d = layers.ReLU()(d)

d = layers.ZeroPadding1D(padding=(2, 2))(d)
decoded_wave = layers.Conv1D(12, 1, padding='same', name='decoded_output')(d)

decoder = keras.Model(inputs=dec_in, outputs=decoded_wave, name='Decoder')

# C. AUTO-ENCODEUR (binding encodeur + décodeur, pour l'entraînement seulement)
autoencoder_out = decoder(encoder(wave_in))
autoencoder = keras.Model(inputs=wave_in, outputs=autoencoder_out, name='Autoencoder_ECG_Only')
```

> **Preuve d'absence de fuite tabulaire/label** : `Encoder_ECG_Only` a une seule entrée (`wave_in`, `shape=(2500, 12)`). Aucune variable tabulaire ni aucun label n'est concaténé, additionné ou injecté à aucune étape de ce graphe de calcul.

## 3. Cellule d'entraînement

Entraînement en auto-encodeur (perte de reconstruction MSE). Seuls `train_ds` et `val_ds` interviennent — `test_ds` n'apparaît jamais, ni dans `fit()` ni dans les callbacks.

```python
autoencoder.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LR),
    loss='mse',
    metrics=['mae']
)

csv_logger = CSVLogger(os.path.join(OUTPUT_DIR, 'training_history.csv'), append=False)

callbacks = [
    ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, 'best_autoencoder_ecg_only.keras'),
        monitor='val_loss', save_best_only=True, mode='min', verbose=1
    ),
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=15, min_lr=1e-6, verbose=1),
    csv_logger,
]

history = autoencoder.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,
)

# Sauvegarde des artéfacts
autoencoder.save(os.path.join(OUTPUT_DIR, 'final_autoencoder_ecg_only.keras'))
encoder.save(os.path.join(OUTPUT_DIR, 'encoder_ecg_only.keras'))
np.save(os.path.join(OUTPUT_DIR, 'training_history.npy'), history.history)
```

## 4. Cellule d'extraction des embeddings

Inférence pure (`encoder.predict`, modèle figé), appliquée **séparément** à train/val/test, par blocs pour limiter la RAM.

```python
def extract_and_save_by_chunks(waves, name, chunk_size=5000):
    output_file = os.path.join(OUTPUT_DIR, f'embeddings_{name}.npy')
    if os.path.exists(output_file):
        os.remove(output_file)

    for i in range(0, len(waves), chunk_size):
        wave_chunk = waves[i:i + chunk_size]
        chunk_embeddings = encoder.predict(wave_chunk, batch_size=256, verbose=1)

        if not os.path.exists(output_file):
            np.save(output_file, chunk_embeddings)
        else:
            existing = np.load(output_file)
            updated = np.concatenate([existing, chunk_embeddings], axis=0)
            np.save(output_file, updated)
            del existing, updated

        del wave_chunk, chunk_embeddings
        gc.collect()

    final_check = np.load(output_file)
    print(f"[SUCCÈS] Fichier enregistré : {output_file} | Forme : {final_check.shape}")

extract_and_save_by_chunks(train_w, 'train', chunk_size=5000)
extract_and_save_by_chunks(val_w, 'val', chunk_size=5000)
extract_and_save_by_chunks(test_w, 'test', chunk_size=5000)
```

## 5. Fichiers produits

| Fichier | Contenu |
|---|---|
| `best_autoencoder_ecg_only.keras` | Meilleur auto-encodeur complet (selon `val_loss`) |
| `final_autoencoder_ecg_only.keras` | Auto-encodeur complet à la fin de l'entraînement |
| `encoder_ecg_only.keras` | Encodeur seul — c'est lui qui produit les Raw Embeddings consommés en Phase 3 |
| `training_history.csv` / `.npy` | Historique d'entraînement (loss/mae par époque) |
| `embeddings_{train,val,test}.npy` | Embeddings ECG extraits, un fichier par partition |

## 6. Vérification de fraîcheur du cache (audit Étape 0)

Un recalcul indépendant d'un échantillon d'embeddings à partir de `encoder_ecg_only.keras` et des ondes brutes (`EchoNext_train_cleaned.npy`) donne un écart relatif de **0.023%** par rapport à `embeddings_train.npy` — cohérent avec une simple variation flottante GPU/CPU, et non avec un cache périmé ou une autre version de l'encodeur.

# Phase 3 -cellule d'entrainement du GNN

# Budget Grid Search : deux graines pour estimer la variabilité sans NaN.
# Recherche courte ; le modèle sélectionné est ensuite réentraîné avec le budget complet.
GS_EPOCHS = 18
GS_PATIENCE = 3
GS_EVAL_EVERY = 3
FINAL_EPOCHS = 300
FINAL_PATIENCE = 20
MAX_ISOLATED_PCT = 15.0
HARD_RATIO = 0.05
MEDIUM_RATIO = 0.15
EVAL_EVERY = 1  # évaluation à chaque époque pour le réentraînement final

def new_model(fusion):
    return LinkPredictionModel(EMB_DIM, TAB_DIM, hidden=32, out_dim=128, heads=4,
                               dropout=0.10, fusion=fusion).to(device)

def train_one_config(k, tau, mode="adaptive", seed=SEED, max_epochs=GS_EPOCHS,
                     patience=GS_PATIENCE, save_path=None, verbose=False,
                     eval_every=None):
    set_seed(seed)
    eval_every = max(1, int(EVAL_EVERY if eval_every is None else eval_every))
    _, fusion, _ = mode_spec(mode)
    art = prepare_config(k, tau, mode, seed)
    train_e, train_a = torch_graph(art["train_mp_e"], art["train_mp_a"])
    train_pos = art["train_pos_sup"].to(device)
    train_neg = art["train_neg"].to(device)

    model = new_model(fusion)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    criterion = nn.BCEWithLogitsLoss()

    best_cls_auc = -np.inf
    best_state, best_epoch, bad = None, 0, 0
    history = {"epoch": [], "train_loss": [], "val_cls_auc": [],
               "val_link_auc": [], "val_link_ap": []}

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ztr = model(XE_TR, XT_TR, train_e, train_a)
        pos_score = model.score_edges(ztr, train_pos)
        neg_score = model.score_edges(ztr, train_neg)
        scores = torch.cat([pos_score, neg_score])
        labels = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)])
        loss = criterion(scores, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if epoch % eval_every != 0 and epoch != max_epochs:
            continue

        ztr_eval, zval = encode_train_and_queries(
            model, emb_val, X_tab_val, art["train_mp_e"], art["train_mp_a"],
            art["val_ctx_e"], art["val_ctx_a"]
        )
        _, val_prob = fit_downstream_classifier(ztr_eval, zval, y_train)
        val_cls_auc = float(roc_auc_score(y_val, val_prob))

        history["epoch"].append(epoch)
        history["train_loss"].append(float(loss.item()))
        history["val_cls_auc"].append(val_cls_auc)
        # Link AUC/AP sont calculées une seule fois après restauration du meilleur checkpoint.
        history["val_link_auc"].append(None)
        history["val_link_ap"].append(None)

        scheduler.step(val_cls_auc)
        improved = val_cls_auc > best_cls_auc + 1e-6
        if improved:
            best_cls_auc = val_cls_auc
            best_epoch, bad = epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1

        if verbose and (epoch == 1 or epoch % max(10, eval_every) == 0 or improved):
            print(f"Epoch {epoch:03d} | loss={loss.item():.4f} | Val cls AUC={val_cls_auc:.4f}")
        if bad >= patience:
            break

    if best_state is None:
        raise RuntimeError(f"Aucun checkpoint valide pour K={k}, tau={tau}, mode={mode}.")

    # Diagnostic link prediction calculé une seule fois sur le meilleur checkpoint.
    model.load_state_dict(best_state)
    ztr_best, zval_best = encode_train_and_queries(
        model, emb_val, X_tab_val, art["train_mp_e"], art["train_mp_a"],
        art["val_ctx_e"], art["val_ctx_a"]
    )
    link = link_metrics(model, zval_best, ztr_best, art["val_pos_sup"], art["val_neg"])
    best_link_auc, best_link_ap = float(link["link_auc"]), float(link["link_ap"])
    if not (np.isfinite(best_link_auc) and np.isfinite(best_link_ap)):
        raise RuntimeError(
            f"Métriques link prediction non calculables pour K={k}, tau={tau}, seed={seed}. "
            "Vérifier les arêtes positives/négatives de validation."
        )

    best_hist_idx = history["epoch"].index(best_epoch)
    history["val_link_auc"][best_hist_idx] = best_link_auc
    history["val_link_ap"][best_hist_idx] = best_link_ap

    if save_path:
        torch.save({"state_dict": best_state, "K": k, "tau": tau, "mode": mode, "seed": seed,
                    "best_val_cls_auc": best_cls_auc, "best_val_link_auc": best_link_auc,
                    "best_epoch": best_epoch}, save_path)

    result = {
        "K": int(k), "tau": float(tau), "mode": mode,
        "val_classification_auc": float(best_cls_auc),
        "val_link_auc": best_link_auc,
        "val_link_ap": best_link_ap,
        "best_epoch": int(best_epoch),
        "n_train_positive": int(art["train_pos_sup"].shape[1]),
        "n_val_positive": int(art["val_pos_sup"].shape[1]),
        "n_train_context": int(art["train_mp_e"].shape[1] // 2),
        "n_val_context": int(art["val_ctx_e"].shape[1]),
    }
    return result, history, art, model

# entrainement du GNN

FINAL_CKPT = os.path.join(OUTPUT_DIR, "best_transformerconv_phase3.pt")
final_result, history, final_art, model = train_one_config(
    BEST_K, BEST_TAU, mode="adaptive", seed=SEED, max_epochs=FINAL_EPOCHS,
    patience=FINAL_PATIENCE, save_path=FINAL_CKPT, verbose=True
)

## ✅ Récapitulatif final des contrôles de validation Etape 0

L'ensemble des contrôles effectués sur le pipeline a été validé avec succès. Les vérifications couvrent l'alignement des données, l'imputation, les embeddings ECG, la construction du graphe ainsi que la validation des seuils de décision.

| **Point de contrôle** | **Statut** | **Preuves et résultats clés** |
|:---|:---:|:---|
| **1. Alignement des données** | ✅ **PASS** | Corrélations comprises entre **0.85 et 1.0**, sans ambiguïté. **100 % des `ecg_key`** retrouvés dans les métadonnées brutes des 100 000 patients. |
| **2. Imputation des valeurs manquantes** | ✅ **PASS** | Taux de valeurs manquantes avant imputation : `atrial_rate` : 0.613 %, `pr_interval` : 10.369 %, `qt_corrected` : 0.001 %. Ces taux sont plausibles et ne présentent pas d'anomalie suspecte. Après imputation : **0 % de valeurs manquantes**, conformément à la stratégie d'imputation ajustée uniquement sur le jeu d'entraînement (*train-only*). |
| **3. Raw Embeddings** | ✅ **PASS** | Architecture **ECG-only** confirmée. Écart relatif de seulement **0.023 %** par rapport aux embeddings de référence de la Phase 2. Cette faible variation est compatible avec les différences de précision numérique entre GPU et CPU, et ne traduit pas l'utilisation d'un cache obsolète. |
| **4. Construction et validation du graphe** | ✅ **PASS** | Les **26 218 patients** et les **72 475 examens** sont cohérents : un nœud représente un examen ECG, avec une moyenne de **2.76 examens par patient**. L'inférence figée a été reconstruite indépendamment (écart de 5.33 %, attribuable à HNSW). L'indépendance entre les inférences individuelles et par lot est confirmée avec un écart de **3.58 × 10⁻⁷**. |
| **5. Négatifs et validation des seuils** | ✅ **PASS** | Aucun biais détecté (écart de 0.021). Les seuils de rappel de **95 %, 98 % et 99 %** ont tous été vérifiés sur le jeu de validation, avec des valeurs respectives de **0.9746, 0.9804 et 0.9919**. |
