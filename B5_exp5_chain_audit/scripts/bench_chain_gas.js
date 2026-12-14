"use strict";

const fs = require("fs");
const path = require("path");
const hre = require("hardhat");
const { ethers } = hre;

const MODE_SPARSE_SKIP = 0;
const MODE_PASS_THROUGH = 1;
const MODE_ASM_ADD = 2;
const MODE_ASM_REFRESH = 3;

const ROOT_DIR = path.resolve(__dirname, "..");
const RESULTS_DIR = path.join(ROOT_DIR, "results");
const B3_RESULTS = path.resolve(ROOT_DIR, "..", "B3_exp3_dbcs_cssc", "results");
const B4_RESULTS = path.resolve(ROOT_DIR, "..", "B4_exp4_rvsa_e2e", "results");

function ensureDir(dir) {
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
}

function parseCsv(filePath) {
  const raw = fs.readFileSync(filePath, "utf8").trim();
  const lines = raw.split(/\r?\n/);
  if (lines.length === 0) return [];
  const parseLine = (line) => {
    const out = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === "," && !inQuotes) {
        out.push(cur);
        cur = "";
      } else {
        cur += ch;
      }
    }
    out.push(cur);
    return out;
  };
  const headers = parseLine(lines[0]);
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const vals = parseLine(lines[i]);
    const obj = {};
    for (let j = 0; j < headers.length; j++) {
      obj[headers[j]] = vals[j] !== undefined ? vals[j] : "";
    }
    rows.push(obj);
  }
  return rows;
}

function csvEscape(v) {
  const s = String(v);
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

function writeCsv(filePath, headers, rows) {
  const lines = [headers.join(",")];
  for (const r of rows) {
    lines.push(headers.map((h) => csvEscape(r[h] !== undefined ? r[h] : "")).join(","));
  }
  fs.writeFileSync(filePath, lines.join("\n") + "\n", "utf8");
}

function humanBytes(bytes) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(2)} KiB`;
  return `${bytes} B`;
}

function hashTag(str) {
  return ethers.keccak256(ethers.toUtf8Bytes(str));
}

function packModes(modes) {
  let packed = 0n;
  for (let l = 0; l < modes.length; l++) {
    packed |= BigInt(modes[l] & 3) << BigInt(2 * l);
  }
  return packed;
}

function computeRollingDigestJs(rawHashes) {
  let acc = ethers.ZeroHash;
  for (const h of rawHashes) {
    acc = ethers.solidityPackedKeccak256(["bytes32", "bytes32"], [acc, h]);
  }
  return acc;
}

function computeBlockInputRootJs(ctx, blockId, rollingDigest, maskHash, modesPacked, prevWRoot) {
  return ethers.solidityPackedKeccak256(
    ["bytes32", "uint32", "bytes32", "bytes32", "uint256", "bytes32"],
    [ctx, blockId, rollingDigest, maskHash, modesPacked, prevWRoot]
  );
}

function computeBlockAttestationDigestJs(
  ctx,
  epoch,
  blockId,
  hIn,
  rho,
  outHash,
  newWRoot,
  modesPacked
) {
  const coder = ethers.AbiCoder.defaultAbiCoder();
  return ethers.keccak256(
    coder.encode(
      ["string", "bytes32", "uint256", "uint32", "bytes32", "bytes32", "bytes32", "bytes32", "uint256"],
      ["AGENTZKFHE_BLOCK_AUDIT_V11", ctx, epoch, blockId, hIn, rho, outHash, newWRoot, modesPacked]
    )
  );
}

function computeShareDigestJs(ctx, agentId, shareHash) {
  const coder = ethers.AbiCoder.defaultAbiCoder();
  return ethers.keccak256(
    coder.encode(["string", "bytes32", "uint32", "bytes32"], ["AGENTZKFHE_SHARE_V11", ctx, agentId, shareHash])
  );
}

function computeConflictDigestJs(ctx, agentId, accusedAddr, badShareHash, consensusShareHash) {
  const coder = ethers.AbiCoder.defaultAbiCoder();
  return ethers.keccak256(
    coder.encode(
      ["string", "bytes32", "uint32", "address", "bytes32", "bytes32"],
      ["AGENTZKFHE_CONFLICT_V11", ctx, agentId, accusedAddr, badShareHash, consensusShareHash]
    )
  );
}

async function signDigest(signer, digest) {
  return signer.signMessage(ethers.getBytes(digest));
}

async function measureTx(txPromiseFn) {
  const t0 = process.hrtime.bigint();
  const tx = await txPromiseFn();
  const t1 = process.hrtime.bigint();
  const receipt = await tx.wait();
  const t2 = process.hrtime.bigint();
  return {
    tx,
    receipt,
    gasUsed: Number(receipt.gasUsed),
    calldataBytes: (tx.data.length - 2) / 2,
    sendMs: Number(t1 - t0) / 1e6,
    receiptMs: Number(t2 - t1) / 1e6,
    localMs: Number(t2 - t0) / 1e6,
  };
}

function distributeLayersAcrossBlocks(numBlocks, totalLayers, skipLayers, refreshLayers) {
  const B = Math.max(1, numBlocks);
  const L = Math.max(B, totalLayers);
  const layersPerBlock = new Array(B).fill(Math.floor(L / B));
  for (let i = 0; i < L % B; i++) layersPerBlock[i] += 1;

  // Assign refresh layers and sparse-skip layers deterministically without exceeding block layers
  const blockModes = layersPerBlock.map((cnt) => new Array(cnt).fill(MODE_ASM_ADD));
  let remRef = Math.min(refreshLayers, L);
  let remSkip = Math.min(skipLayers, Math.max(0, L - remRef));

  // Prioritize block 0 first for refresh so tombstone reclamation can be exercised naturally
  for (let b = 0; b < B && remRef > 0; b++) {
    for (let l = 0; l < blockModes[b].length && remRef > 0; l++) {
      blockModes[b][l] = MODE_ASM_REFRESH;
      remRef--;
    }
  }
  for (let b = B - 1; b >= 0 && remSkip > 0; b--) {
    for (let l = blockModes[b].length - 1; l >= 0 && remSkip > 0; l--) {
      if (blockModes[b][l] === MODE_ASM_ADD) {
        blockModes[b][l] = MODE_SPARSE_SKIP;
        remSkip--;
      }
    }
  }
  return { layersPerBlock, blockModes };
}

async function deployFreshAudit(committeeAddrs, threshold) {
  const Factory = await ethers.getContractFactory("AgentZKFHEAudit");
  const audit = await Factory.deploy(committeeAddrs, threshold);
  await audit.waitForDeployment();
  return audit;
}

async function benchmarkFunctions(committee, relayer) {
  const committeeAddrs = committee.map((s) => s.address);
  const threshold = 3;

  // Warm-up Hardhat EDR VM so timing reflects steady-state local execution
  {
    const warm = await deployFreshAudit(committeeAddrs, threshold);
    const wCtx = hashTag("warmup_ctx");
    await (await warm.createSession(1, wCtx, hashTag("cat"), hashTag("mask"), 1)).wait();
    await (await warm.submitBlockHeaderOnly(wCtx, 0, hashTag("hin"), hashTag("rho"), hashTag("out"))).wait();
  }

  const rows = [];
  const pushRow = (fnName, category, m, storageWrites, scope) => {
    rows.push({
      function: fnName,
      category,
      gas_used: m.gasUsed,
      calldata_bytes: m.calldataBytes,
      storage_writes: storageWrites,
      local_latency_ms: m.localMs.toFixed(3),
      send_latency_ms: m.sendMs.toFixed(3),
      receipt_latency_ms: m.receiptMs.toFixed(3),
      classification: "MeasuredReceipt",
      scope,
    });
  };

  // --- A. BioZKFHE Table VIII Parity Path (3-of-5, 2-block session) ---
  {
    const audit = await deployFreshAudit(committeeAddrs, threshold);
    const ctx = hashTag("parity_ctx_e1");
    const catHash = hashTag("parity_catalog_e1");
    const maskRoot = hashTag("parity_mask_e1");
    const resDigest = hashTag("parity_result_e1");

    const mCreate = await measureTx(() => audit.createSession(1, ctx, catHash, maskRoot, 2));
    pushRow(
      "createSession",
      "BioZKFHE_Parity",
      mCreate,
      6,
      "bind epoch, ctx, catalogHash, maskRoot, expectedBlocks (164 B parity)"
    );

    const mHdr1 = await measureTx(() =>
      audit.submitBlockHeaderOnly(ctx, 0, hashTag("hin_0"), hashTag("rho_0"), hashTag("out_0"))
    );
    pushRow(
      "submitBlockHeaderOnly:first",
      "BioZKFHE_Parity",
      mHdr1,
      3,
      "accept first block header, reject duplicate, store outHash, update coverage (164 B parity)"
    );

    const mHdr2 = await measureTx(() =>
      audit.submitBlockHeaderOnly(ctx, 1, hashTag("hin_1"), hashTag("rho_1"), hashTag("out_1"))
    );
    pushRow(
      "submitBlockHeaderOnly:second",
      "BioZKFHE_Parity",
      mHdr2,
      3,
      "accept second block header and complete coverage (164 B parity)"
    );

    const mConf1 = await measureTx(() =>
      audit.connect(committee[0]).submitCommitteeConfirmation(ctx, resDigest)
    );
    pushRow(
      "submitCommitteeConfirmation:first",
      "BioZKFHE_Parity",
      mConf1,
      3,
      "record first committee confirmation and bind resultDigest (68 B parity)"
    );

    const mConf2 = await measureTx(() =>
      audit.connect(committee[1]).submitCommitteeConfirmation(ctx, resDigest)
    );
    pushRow(
      "submitCommitteeConfirmation:additional",
      "BioZKFHE_Parity",
      mConf2,
      2,
      "record additional committee confirmation (68 B parity)"
    );

    const mConf3 = await measureTx(() =>
      audit.connect(committee[2]).submitCommitteeConfirmation(ctx, resDigest)
    );
    pushRow(
      "submitCommitteeConfirmation:threshold",
      "BioZKFHE_Parity",
      mConf3,
      2,
      "record threshold (3rd) committee confirmation (68 B parity)"
    );

    const mFin = await measureTx(() => audit.finalizeSession(ctx, resDigest));
    pushRow(
      "finalizeSession:parity",
      "BioZKFHE_Parity",
      mFin,
      1,
      "coverage check, threshold check, resultDigest match, set finalized (68 B parity)"
    );
  }

  // --- B. AgentZKFHE 1.1 Primary Path (Aggregated Relay + 3-of-5 ECDSA) ---
  {
    const audit = await deployFreshAudit(committeeAddrs, threshold);
    const ctx = hashTag("v11_primary_ctx_e1");
    await (await audit.createSession(1, ctx, hashTag("v11_cat"), hashTag("v11_maskroot"), 4)).wait();

    const runAggCase = async (blockId, numLayers, refreshCount, label, scopeText) => {
      const modes = new Array(numLayers).fill(MODE_ASM_ADD);
      for (let i = 0; i < refreshCount; i++) modes[i] = MODE_ASM_REFRESH;
      const modesPacked = packModes(modes);
      const layerOrder = Array.from({ length: numLayers }, (_, i) => i);
      const rollingDigest = hashTag(`rolling_${label}`);
      const maskHash = hashTag(`mask_${label}`);
      const prevWRoot = ethers.ZeroHash;
      const hIn = computeBlockInputRootJs(ctx, blockId, rollingDigest, maskHash, modesPacked, prevWRoot);
      const rho = hashTag(`rho_${label}`);
      const outHash = hashTag(`out_${label}`);
      const newWRoot = hashTag(`newW_${label}`);

      const mAnchor = await measureTx(() =>
        audit.anchorBlockSpec(ctx, blockId, numLayers, modesPacked, rollingDigest, maskHash)
      );
      if (blockId === 0) {
        pushRow(
          "anchorBlockSpec",
          "AgentZKFHE_v11_Primary",
          mAnchor,
          5,
          "anchor per-block expected layers, 2-bit modes, rolling input root, mask digest, h_in"
        );
      }

      const attDigest = computeBlockAttestationDigestJs(
        ctx,
        1,
        blockId,
        hIn,
        rho,
        outHash,
        newWRoot,
        modesPacked
      );
      const sigs = await Promise.all([
        signDigest(committee[0], attDigest),
        signDigest(committee[1], attDigest),
        signDigest(committee[2], attDigest),
      ]);

      const header = {
        ctx,
        epoch: 1,
        blockId,
        numLayers,
        modesPacked,
        rollingInputDigest: rollingDigest,
        maskHash,
        prevWRoot,
        hIn,
        rho,
        outHash,
        newWRoot,
      };

      const mSub = await measureTx(() =>
        audit.connect(relayer).submitBlockAuditAggregated(header, layerOrder, sigs)
      );
      pushRow(label, "AgentZKFHE_v11_Primary", mSub, 4 + refreshCount, scopeText);
    };

    await runAggCase(
      0,
      4,
      0,
      "submitBlockAuditAggregated:H4_noRefresh",
      "relay 5-gate audit + 3-of-5 ECDSA verify + lock newWRoot (H=4, 0 refresh)"
    );
    await runAggCase(
      1,
      8,
      0,
      "submitBlockAuditAggregated:H8_noRefresh",
      "relay 5-gate audit + 3-of-5 ECDSA verify + lock newWRoot (H=8, 0 refresh)"
    );
    await runAggCase(
      2,
      8,
      1,
      "submitBlockAuditAggregated:H8_refresh1",
      "relay 5-gate audit + 3-of-5 ECDSA verify + 1 layer ASM_REFRESH timestamp update"
    );
    await runAggCase(
      3,
      8,
      8,
      "submitBlockAuditAggregated:H8_refreshAll8",
      "relay 5-gate audit + 3-of-5 ECDSA verify + all 8 layers ASM_REFRESH timestamp updates"
    );

    const mFinAgg = await measureTx(() => audit.finalizeSession(ctx, hashTag("v11_res_e1")));
    pushRow(
      "finalizeSession:aggregated",
      "AgentZKFHE_v11_Primary",
      mFinAgg,
      2,
      "finalize session whose blocks all passed aggregated t-of-n ECDSA attestation"
    );
  }

  // --- C. Dynamic Tombstone Reclamation & Pure-Audit Conflict Evidence ---
  {
    const audit = await deployFreshAudit(committeeAddrs, threshold);
    const ctx1 = hashTag("dyn_ctx_e1");
    await (await audit.createSession(1, ctx1, hashTag("dyn_cat1"), hashTag("dyn_m1"), 1)).wait();

    const mTomb = await measureTx(() => audit.recordTombstone(0, 2, 1));
    pushRow(
      "recordTombstone",
      "AgentZKFHE_v11_Dynamic",
      mTomb,
      2,
      "mark vacated cross-bucket unit as tombstone at epoch t_tomb without -DeltaW"
    );

    // Epoch 2 refreshes all 2 layers of block 0 so tombstone becomes reclaimable
    const ctx2 = hashTag("dyn_ctx_e2");
    await (await audit.createSession(2, ctx2, hashTag("dyn_cat2"), hashTag("dyn_m2"), 1)).wait();
    const modes2 = packModes([MODE_ASM_REFRESH, MODE_ASM_REFRESH]);
    const roll2 = hashTag("dyn_roll2");
    const mask2 = hashTag("dyn_mask2");
    const hIn2 = computeBlockInputRootJs(ctx2, 0, roll2, mask2, modes2, ethers.ZeroHash);
    const rho2 = hashTag("dyn_rho2");
    const out2 = hashTag("dyn_out2");
    const w2 = hashTag("dyn_w2");
    await (await audit.anchorBlockSpec(ctx2, 0, 2, modes2, roll2, mask2)).wait();
    const att2 = computeBlockAttestationDigestJs(ctx2, 2, 0, hIn2, rho2, out2, w2, modes2);
    const sigs2 = await Promise.all([
      signDigest(committee[0], att2),
      signDigest(committee[1], att2),
      signDigest(committee[2], att2),
    ]);
    await (
      await audit.submitBlockAuditAggregated(
        {
          ctx: ctx2,
          epoch: 2,
          blockId: 0,
          numLayers: 2,
          modesPacked: modes2,
          rollingInputDigest: roll2,
          maskHash: mask2,
          prevWRoot: ethers.ZeroHash,
          hIn: hIn2,
          rho: rho2,
          outHash: out2,
          newWRoot: w2,
        },
        [0, 1],
        sigs2
      )
    ).wait();

    const mReclaim = await measureTx(() => audit.reclaimTombstone(0, 2, 2));
    pushRow(
      "reclaimTombstone:H2",
      "AgentZKFHE_v11_Dynamic",
      mReclaim,
      2,
      "verify min_l lastRefreshEpoch[b][l] > t_tomb and clear tombstone slot"
    );

    // Pure-audit Route 1 bad-committee conflict evidence (0 ETH)
    const badMember = committee[4];
    const badShareHash = hashTag("bad_share_p5");
    const consensusShareHash = hashTag("honest_consensus_share");
    const badSig = await signDigest(badMember, computeShareDigestJs(ctx2, 7, badShareHash));
    const confDigest = computeConflictDigestJs(
      ctx2,
      7,
      badMember.address,
      badShareHash,
      consensusShareHash
    );
    const honestSigs = await Promise.all([
      signDigest(committee[0], confDigest),
      signDigest(committee[1], confDigest),
      signDigest(committee[2], confDigest),
    ]);

    const mConflict = await measureTx(() =>
      audit.reportShareConflict(
        ctx2,
        7,
        badMember.address,
        badShareHash,
        consensusShareHash,
        badSig,
        honestSigs
      )
    );
    pushRow(
      "reportShareConflict:t3_noETH",
      "AgentZKFHE_v11_Exception",
      mConflict,
      2,
      "pure-audit Route 1 poisoning evidence: verify accused sig + 3 honest sigs, suspend member"
    );
  }

  return rows;
}

async function benchmarkInputRootAblation(committee, relayer) {
  const committeeAddrs = committee.map((s) => s.address);
  const threshold = 3;
  const pieceCounts = [2, 4, 8, 16, 32, 64, 128];
  const numLayers = 8;
  const modes = new Array(numLayers).fill(MODE_ASM_ADD);
  const modesPacked = packModes(modes);
  const layerOrder = Array.from({ length: numLayers }, (_, i) => i);

  const rows = [];
  for (const mCount of pieceCounts) {
    // Fresh contract per pair so cold/warm storage costs are identical between Raw and Rolling
    const rawHashes = Array.from({ length: mCount }, (_, i) => hashTag(`piece_${mCount}_${i}`));
    const rollingDigest = computeRollingDigestJs(rawHashes);
    const maskHash = hashTag(`abl_mask_${mCount}`);
    const rho = hashTag(`abl_rho_${mCount}`);
    const outHash = hashTag(`abl_out_${mCount}`);
    const newWRoot = hashTag(`abl_w_${mCount}`);

    // 1) Raw Hash Array
    const auditRaw = await deployFreshAudit(committeeAddrs, threshold);
    const ctxRaw = hashTag(`abl_raw_ctx_${mCount}`);
    await (await auditRaw.createSession(1, ctxRaw, hashTag("cat"), hashTag("mr"), 1)).wait();
    await (await auditRaw.anchorBlockSpec(ctxRaw, 0, numLayers, modesPacked, rollingDigest, maskHash)).wait();
    const hInRaw = computeBlockInputRootJs(ctxRaw, 0, rollingDigest, maskHash, modesPacked, ethers.ZeroHash);
    const attRaw = computeBlockAttestationDigestJs(ctxRaw, 1, 0, hInRaw, rho, outHash, newWRoot, modesPacked);
    const sigsRaw = await Promise.all([
      signDigest(committee[0], attRaw),
      signDigest(committee[1], attRaw),
      signDigest(committee[2], attRaw),
    ]);
    const headerRaw = {
      ctx: ctxRaw,
      epoch: 1,
      blockId: 0,
      numLayers,
      modesPacked,
      rollingInputDigest: rollingDigest,
      maskHash,
      prevWRoot: ethers.ZeroHash,
      hIn: hInRaw,
      rho,
      outHash,
      newWRoot,
    };
    const mRaw = await measureTx(() =>
      auditRaw.connect(relayer).submitBlockRawHashArray(headerRaw, layerOrder, rawHashes, sigsRaw)
    );

    // 2) v1.1 Rolling Input Root
    const auditRoll = await deployFreshAudit(committeeAddrs, threshold);
    const ctxRoll = hashTag(`abl_roll_ctx_${mCount}`);
    await (await auditRoll.createSession(1, ctxRoll, hashTag("cat"), hashTag("mr"), 1)).wait();
    await (await auditRoll.anchorBlockSpec(ctxRoll, 0, numLayers, modesPacked, rollingDigest, maskHash)).wait();
    const hInRoll = computeBlockInputRootJs(ctxRoll, 0, rollingDigest, maskHash, modesPacked, ethers.ZeroHash);
    const attRoll = computeBlockAttestationDigestJs(ctxRoll, 1, 0, hInRoll, rho, outHash, newWRoot, modesPacked);
    const sigsRoll = await Promise.all([
      signDigest(committee[0], attRoll),
      signDigest(committee[1], attRoll),
      signDigest(committee[2], attRoll),
    ]);
    const headerRoll = {
      ctx: ctxRoll,
      epoch: 1,
      blockId: 0,
      numLayers,
      modesPacked,
      rollingInputDigest: rollingDigest,
      maskHash,
      prevWRoot: ethers.ZeroHash,
      hIn: hInRoll,
      rho,
      outHash,
      newWRoot,
    };
    const mRoll = await measureTx(() =>
      auditRoll.connect(relayer).submitBlockAuditAggregated(headerRoll, layerOrder, sigsRoll)
    );

    const gasSaved = mRaw.gasUsed - mRoll.gasUsed;
    const gasRedPct = (gasSaved / mRaw.gasUsed) * 100;
    const cdSaved = mRaw.calldataBytes - mRoll.calldataBytes;
    const cdRedPct = (cdSaved / mRaw.calldataBytes) * 100;
    const cdCompX = mRaw.calldataBytes / mRoll.calldataBytes;

    rows.push({
      input_pieces_per_block: mCount,
      num_layers: numLayers,
      threshold,
      raw_array_gas: mRaw.gasUsed,
      rolling_root_gas: mRoll.gasUsed,
      gas_saved: gasSaved,
      gas_reduction_pct: gasRedPct.toFixed(2),
      raw_array_calldata_bytes: mRaw.calldataBytes,
      rolling_root_calldata_bytes: mRoll.calldataBytes,
      calldata_saved_bytes: cdSaved,
      calldata_reduction_pct: cdRedPct.toFixed(2),
      calldata_compression_x: cdCompX.toFixed(2),
      raw_array_latency_ms: mRaw.localMs.toFixed(3),
      rolling_root_latency_ms: mRoll.localMs.toFixed(3),
    });
  }
  return rows;
}

async function runStaticSessionOnChain(committee, relayer, dataset, N, totalBlocks, totalLayers) {
  const committeeAddrs = committee.map((s) => s.address);
  const threshold = 3;
  const { layersPerBlock, blockModes } = distributeLayersAcrossBlocks(totalBlocks, totalLayers, 0, 0);

  // 1) AgentZKFHE 1.1 Aggregated Relay Path (full on-chain execution for all blocks)
  const auditAgg = await deployFreshAudit(committeeAddrs, threshold);
  const ctxAgg = hashTag(`static_agg_${dataset}`);
  let aggSetupGas = 0;
  let aggAnchorGas = 0;
  let aggAuditGas = 0;
  let aggFinGas = 0;
  let aggCalldata = 0;

  const mCreateAgg = await measureTx(() =>
    auditAgg.createSession(1, ctxAgg, hashTag(`cat_${dataset}`), hashTag(`mr_${dataset}`), totalBlocks)
  );
  aggSetupGas += mCreateAgg.gasUsed;
  aggCalldata += mCreateAgg.calldataBytes;

  for (let b = 0; b < totalBlocks; b++) {
    const H = layersPerBlock[b];
    const modesPacked = packModes(blockModes[b]);
    const layerOrder = Array.from({ length: H }, (_, i) => i);
    const rollingDigest = hashTag(`st_roll_${dataset}_${b}`);
    const maskHash = hashTag(`st_mask_${dataset}_${b}`);
    const hIn = computeBlockInputRootJs(ctxAgg, b, rollingDigest, maskHash, modesPacked, ethers.ZeroHash);
    const rho = hashTag(`st_rho_${dataset}_${b}`);
    const outHash = hashTag(`st_out_${dataset}_${b}`);
    const newWRoot = hashTag(`st_w_${dataset}_${b}`);

    const mAnc = await measureTx(() =>
      auditAgg.anchorBlockSpec(ctxAgg, b, H, modesPacked, rollingDigest, maskHash)
    );
    aggAnchorGas += mAnc.gasUsed;
    aggCalldata += mAnc.calldataBytes;

    const att = computeBlockAttestationDigestJs(ctxAgg, 1, b, hIn, rho, outHash, newWRoot, modesPacked);
    const sigs = await Promise.all([
      signDigest(committee[0], att),
      signDigest(committee[1], att),
      signDigest(committee[2], att),
    ]);
    const mSub = await measureTx(() =>
      auditAgg.connect(relayer).submitBlockAuditAggregated(
        {
          ctx: ctxAgg,
          epoch: 1,
          blockId: b,
          numLayers: H,
          modesPacked,
          rollingInputDigest: rollingDigest,
          maskHash,
          prevWRoot: ethers.ZeroHash,
          hIn,
          rho,
          outHash,
          newWRoot,
        },
        layerOrder,
        sigs
      )
    );
    aggAuditGas += mSub.gasUsed;
    aggCalldata += mSub.calldataBytes;
  }

  const mFinAgg = await measureTx(() => auditAgg.finalizeSession(ctxAgg, hashTag(`st_res_${dataset}`)));
  aggFinGas += mFinAgg.gasUsed;
  aggCalldata += mFinAgg.calldataBytes;

  // 2) BioZKFHE Parity Path (createSession + B * submitBlockHeaderOnly + 3 * confirm + finalize)
  const auditPar = await deployFreshAudit(committeeAddrs, threshold);
  const ctxPar = hashTag(`static_par_${dataset}`);
  const resPar = hashTag(`st_par_res_${dataset}`);
  let parGas = 0;
  let parCalldata = 0;

  const mCreatePar = await measureTx(() =>
    auditPar.createSession(1, ctxPar, hashTag(`cat_${dataset}`), hashTag(`mr_${dataset}`), totalBlocks)
  );
  parGas += mCreatePar.gasUsed;
  parCalldata += mCreatePar.calldataBytes;

  for (let b = 0; b < totalBlocks; b++) {
    const mHdr = await measureTx(() =>
      auditPar.submitBlockHeaderOnly(
        ctxPar,
        b,
        hashTag(`par_hin_${dataset}_${b}`),
        hashTag(`par_rho_${dataset}_${b}`),
        hashTag(`par_out_${dataset}_${b}`)
      )
    );
    parGas += mHdr.gasUsed;
    parCalldata += mHdr.calldataBytes;
  }
  for (let k = 0; k < threshold; k++) {
    const mConf = await measureTx(() =>
      auditPar.connect(committee[k]).submitCommitteeConfirmation(ctxPar, resPar)
    );
    parGas += mConf.gasUsed;
    parCalldata += mConf.calldataBytes;
  }
  const mFinPar = await measureTx(() => auditPar.finalizeSession(ctxPar, resPar));
  parGas += mFinPar.gasUsed;
  parCalldata += mFinPar.calldataBytes;

  const aggTotalGas = aggSetupGas + aggAnchorGas + aggAuditGas + aggFinGas;
  return {
    workload: dataset,
    scope: "static_1step",
    N,
    T: 1,
    total_block_submissions: totalBlocks,
    total_layers: totalLayers,
    total_refresh_layers: 0,
    total_tombstones_recorded: 0,
    total_tombstones_reclaimed: 0,
    v11_setup_gas: aggSetupGas,
    v11_anchor_gas: aggAnchorGas,
    v11_audit_gas: aggAuditGas,
    v11_finalize_gas: aggFinGas,
    v11_tombstone_gas: 0,
    v11_total_gas: aggTotalGas,
    v11_gas_per_step: aggTotalGas,
    v11_gas_per_block: Math.round(aggTotalGas / totalBlocks),
    v11_calldata_bytes: aggCalldata,
    v11_calldata_human: humanBytes(aggCalldata),
    parity_total_gas: parGas,
    parity_gas_per_step: parGas,
    parity_calldata_bytes: parCalldata,
    parity_calldata_human: humanBytes(parCalldata),
    classification: "MeasuredFullSessionOnChain",
  };
}

async function runDynamic30StepOnChain(committee, relayer, dataset, N, stepRows) {
  const committeeAddrs = committee.map((s) => s.address);
  const threshold = 3;
  const T = stepRows.length;

  const auditAgg = await deployFreshAudit(committeeAddrs, threshold);
  const auditPar = await deployFreshAudit(committeeAddrs, threshold);

  let totalBlocks = 0;
  let totalLayers = 0;
  let totalRefresh = 0;
  let totalTombRec = 0;
  let totalTombReclaim = 0;

  let aggSetupGas = 0;
  let aggAnchorGas = 0;
  let aggAuditGas = 0;
  let aggFinGas = 0;
  let aggTombGas = 0;
  let aggCalldata = 0;

  let parGas = 0;
  let parCalldata = 0;

  const prevWRootMap = new Map();
  const activeTombstones = []; // { blockId, unitId, numLayers }
  let nextUnitId = 1;

  for (let idx = 0; idx < T; idx++) {
    const row = stepRows[idx];
    const epoch = idx + 1;
    const allocB = parseInt(row.num_blocks, 10);
    const rvsaInst = parseInt(row.rvsa_micro_instances || "0", 10);
    const remBind = rvsaInst % 64;
    const B =
      rvsaInst > 0 && allocB < 64 && remBind > 0 && remBind <= allocB
        ? remBind
        : allocB;
    const L = parseInt(row.active_layers || row.num_layers, 10);
    const skipL = parseInt(row.sparse_skip_layers || "0", 10);
    const refL = parseInt(row.refresh_layers || "0", 10);
    const migs = parseInt(row.migrations || "0", 10);

    totalBlocks += B;
    totalLayers += L;
    totalRefresh += refL;

    const { layersPerBlock, blockModes } = distributeLayersAcrossBlocks(B, L, skipL, refL);

    // --- 1) v1.1 Aggregated Relay Path ---
    const ctxAgg = hashTag(`dyn_agg_${dataset}_e${epoch}`);
    const mCreateAgg = await measureTx(() =>
      auditAgg.createSession(epoch, ctxAgg, hashTag(`dcat_${dataset}_${epoch}`), hashTag(`dmr_${epoch}`), B)
    );
    aggSetupGas += mCreateAgg.gasUsed;
    aggCalldata += mCreateAgg.calldataBytes;

    for (let b = 0; b < B; b++) {
      const H = layersPerBlock[b];
      const modesPacked = packModes(blockModes[b]);
      const layerOrder = Array.from({ length: H }, (_, i) => i);
      const prevWRoot = prevWRootMap.get(b) || ethers.ZeroHash;
      const rollingDigest = hashTag(`dyn_roll_${dataset}_${epoch}_${b}`);
      const maskHash = hashTag(`dyn_mask_${dataset}_${epoch}_${b}`);
      const hIn = computeBlockInputRootJs(ctxAgg, b, rollingDigest, maskHash, modesPacked, prevWRoot);
      const rho = hashTag(`dyn_rho_${dataset}_${epoch}_${b}`);
      const outHash = hashTag(`dyn_out_${dataset}_${epoch}_${b}`);
      const newWRoot = hashTag(`dyn_w_${dataset}_${epoch}_${b}`);

      const mAnc = await measureTx(() =>
        auditAgg.anchorBlockSpec(ctxAgg, b, H, modesPacked, rollingDigest, maskHash)
      );
      aggAnchorGas += mAnc.gasUsed;
      aggCalldata += mAnc.calldataBytes;

      const att = computeBlockAttestationDigestJs(ctxAgg, epoch, b, hIn, rho, outHash, newWRoot, modesPacked);
      const sigs = await Promise.all([
        signDigest(committee[0], att),
        signDigest(committee[1], att),
        signDigest(committee[2], att),
      ]);
      const mSub = await measureTx(() =>
        auditAgg.connect(relayer).submitBlockAuditAggregated(
          {
            ctx: ctxAgg,
            epoch,
            blockId: b,
            numLayers: H,
            modesPacked,
            rollingInputDigest: rollingDigest,
            maskHash,
            prevWRoot,
            hIn,
            rho,
            outHash,
            newWRoot,
          },
          layerOrder,
          sigs
        )
      );
      aggAuditGas += mSub.gasUsed;
      aggCalldata += mSub.calldataBytes;
      prevWRootMap.set(b, newWRoot);
    }

    // Record real cross-bucket migration tombstones
    for (let m = 0; m < migs; m++) {
      const targetBlk = m % B;
      const unitId = nextUnitId++;
      const mTomb = await measureTx(() => auditAgg.recordTombstone(targetBlk, unitId, epoch));
      aggTombGas += mTomb.gasUsed;
      aggCalldata += mTomb.calldataBytes;
      totalTombRec += 1;
      activeTombstones.push({ blockId: targetBlk, unitId, numLayers: layersPerBlock[targetBlk] });
    }

    // Reclaim any tombstone whose block has refreshed all layers after t_tomb
    for (let k = activeTombstones.length - 1; k >= 0; k--) {
      const tb = activeTombstones[k];
      const ready = await auditAgg.canReclaimTombstone(tb.blockId, tb.unitId, tb.numLayers);
      if (ready) {
        const mRec = await measureTx(() =>
          auditAgg.reclaimTombstone(tb.blockId, tb.unitId, tb.numLayers)
        );
        aggTombGas += mRec.gasUsed;
        aggCalldata += mRec.calldataBytes;
        totalTombReclaim += 1;
        activeTombstones.splice(k, 1);
      }
    }

    const mFinAgg = await measureTx(() =>
      auditAgg.finalizeSession(ctxAgg, hashTag(`dyn_res_${dataset}_${epoch}`))
    );
    aggFinGas += mFinAgg.gasUsed;
    aggCalldata += mFinAgg.calldataBytes;

    // --- 2) BioZKFHE Parity Path ---
    const ctxPar = hashTag(`dyn_par_${dataset}_e${epoch}`);
    const resPar = hashTag(`dyn_par_res_${dataset}_${epoch}`);
    const mCreatePar = await measureTx(() =>
      auditPar.createSession(epoch, ctxPar, hashTag(`dcat_${dataset}_${epoch}`), hashTag(`dmr_${epoch}`), B)
    );
    parGas += mCreatePar.gasUsed;
    parCalldata += mCreatePar.calldataBytes;

    for (let b = 0; b < B; b++) {
      const mHdr = await measureTx(() =>
        auditPar.submitBlockHeaderOnly(
          ctxPar,
          b,
          hashTag(`dp_hin_${dataset}_${epoch}_${b}`),
          hashTag(`dp_rho_${dataset}_${epoch}_${b}`),
          hashTag(`dp_out_${dataset}_${epoch}_${b}`)
        )
      );
      parGas += mHdr.gasUsed;
      parCalldata += mHdr.calldataBytes;
    }
    for (let k = 0; k < threshold; k++) {
      const mConf = await measureTx(() =>
        auditPar.connect(committee[k]).submitCommitteeConfirmation(ctxPar, resPar)
      );
      parGas += mConf.gasUsed;
      parCalldata += mConf.calldataBytes;
    }
    const mFinPar = await measureTx(() => auditPar.finalizeSession(ctxPar, resPar));
    parGas += mFinPar.gasUsed;
    parCalldata += mFinPar.calldataBytes;
  }

  const aggTotalGas = aggSetupGas + aggAnchorGas + aggAuditGas + aggFinGas + aggTombGas;
  return {
    workload: dataset,
    scope: `dynamic_${T}step`,
    N,
    T,
    total_block_submissions: totalBlocks,
    total_layers: totalLayers,
    total_refresh_layers: totalRefresh,
    total_tombstones_recorded: totalTombRec,
    total_tombstones_reclaimed: totalTombReclaim,
    v11_setup_gas: aggSetupGas,
    v11_anchor_gas: aggAnchorGas,
    v11_audit_gas: aggAuditGas,
    v11_finalize_gas: aggFinGas,
    v11_tombstone_gas: aggTombGas,
    v11_total_gas: aggTotalGas,
    v11_gas_per_step: Math.round(aggTotalGas / T),
    v11_gas_per_block: Math.round(aggTotalGas / totalBlocks),
    v11_calldata_bytes: aggCalldata,
    v11_calldata_human: humanBytes(aggCalldata),
    parity_total_gas: parGas,
    parity_gas_per_step: Math.round(parGas / T),
    parity_calldata_bytes: parCalldata,
    parity_calldata_human: humanBytes(parCalldata),
    classification: "MeasuredFull30StepOnChain",
  };
}

async function main() {
  ensureDir(RESULTS_DIR);
  const tStart = process.hrtime.bigint();

  const signers = await ethers.getSigners();
  const committee = signers.slice(1, 6); // 5 committee members (t=3, n=5)
  const threshold = 3;
  const relayer = signers[6];

  console.log("=== [B5] 1/3 Measuring per-function Gas / Calldata / Latency ===");
  const fnRows = await benchmarkFunctions(committee, relayer);
  writeCsv(
    path.join(RESULTS_DIR, "b5_contract_function_cost.csv"),
    [
      "function",
      "category",
      "gas_used",
      "calldata_bytes",
      "storage_writes",
      "local_latency_ms",
      "send_latency_ms",
      "receipt_latency_ms",
      "classification",
      "scope",
    ],
    fnRows
  );
  console.log(`  Wrote ${fnRows.length} function rows.`);

  console.log("=== [B5] 2/3 Measuring Raw Hash Array vs v1.1 Rolling Input Root ===");
  const ablRows = await benchmarkInputRootAblation(committee, relayer);
  writeCsv(
    path.join(RESULTS_DIR, "b5_input_root_ablation.csv"),
    [
      "input_pieces_per_block",
      "num_layers",
      "threshold",
      "raw_array_gas",
      "rolling_root_gas",
      "gas_saved",
      "gas_reduction_pct",
      "raw_array_calldata_bytes",
      "rolling_root_calldata_bytes",
      "calldata_saved_bytes",
      "calldata_reduction_pct",
      "calldata_compression_x",
      "raw_array_latency_ms",
      "rolling_root_latency_ms",
    ],
    ablRows
  );
  console.log(`  Wrote ${ablRows.length} ablation rows.`);

  console.log("=== [B5] 3/3 Running full on-chain Static & 30-Step Dynamic scaling ===");
  const staticCsv = parseCsv(path.join(B3_RESULTS, "b3_static_scaling.csv"));
  const b4StaticOps = parseCsv(path.join(B4_RESULTS, "b4_static_rvsa_ops.csv"));
  const b4Map = new Map(b4StaticOps.map((r) => [r.dataset, r]));

  const staticTargets = staticCsv
    .filter((r) => r.method === "DBCS-DP" && r.dataset.startsWith("as_caida_"))
    .sort((a, b) => parseInt(a.N, 10) - parseInt(b.N, 10));

  const sessionRows = [];
  for (const r of staticTargets) {
    const N = parseInt(r.N, 10);
    const totalBlocks = parseInt(r.blocks_or_chunks, 10);
    const totalLayers = parseInt(r.layers_or_parts, 10);
    if (b4Map.has(r.dataset)) {
      const b4r = b4Map.get(r.dataset);
      if (parseInt(b4r.total_blocks, 10) !== totalBlocks || parseInt(b4r.total_layers, 10) !== totalLayers) {
        throw new Error(`Mismatch between B3 and B4 on ${r.dataset}`);
      }
    }
    const res = await runStaticSessionOnChain(committee, relayer, r.dataset, N, totalBlocks, totalLayers);
    sessionRows.push(res);
    console.log(
      `  [Static] ${r.dataset} (B=${totalBlocks}, H=${totalLayers}): v1.1=${res.v11_total_gas} gas (${res.v11_calldata_human}), parity=${res.parity_total_gas} gas (${res.parity_calldata_human})`
    );
  }

  const dynStepsCsv = parseCsv(path.join(B3_RESULTS, "b3_dynamic_steps.csv"));
  const dynSummaryCsv = parseCsv(path.join(B3_RESULTS, "b3_dynamic_summary.csv"));
  const dynNMap = new Map(
    dynSummaryCsv.filter((r) => r.variant === "DBCS-Full").map((r) => [r.dataset, parseInt(r.N, 10)])
  );

  const dynOrder = ["routing_L2_N64_T30", "battle_L1_N64_T30", "as733_N1024_T30"];
  for (const ds of dynOrder) {
    const steps = dynStepsCsv
      .filter((r) => r.dataset === ds && r.variant === "DBCS-Full")
      .sort((a, b) => parseInt(a.t, 10) - parseInt(b.t, 10));
    if (steps.length === 0) throw new Error(`No DBCS-Full steps found for ${ds}`);
    const N = dynNMap.get(ds) || 64;
    const res = await runDynamic30StepOnChain(committee, relayer, ds, N, steps);
    sessionRows.push(res);
    console.log(
      `  [Dynamic] ${ds} (T=${steps.length}, B_sum=${res.total_block_submissions}, ref=${res.total_refresh_layers}, tomb=${res.total_tombstones_recorded}): v1.1=${res.v11_total_gas} gas (${res.v11_calldata_human}), parity=${res.parity_total_gas} gas`
    );
  }

  writeCsv(
    path.join(RESULTS_DIR, "b5_session_gas_scaling.csv"),
    [
      "workload",
      "scope",
      "N",
      "T",
      "total_block_submissions",
      "total_layers",
      "total_refresh_layers",
      "total_tombstones_recorded",
      "total_tombstones_reclaimed",
      "v11_setup_gas",
      "v11_anchor_gas",
      "v11_audit_gas",
      "v11_finalize_gas",
      "v11_tombstone_gas",
      "v11_total_gas",
      "v11_gas_per_step",
      "v11_gas_per_block",
      "v11_calldata_bytes",
      "v11_calldata_human",
      "parity_total_gas",
      "parity_gas_per_step",
      "parity_calldata_bytes",
      "parity_calldata_human",
      "classification",
    ],
    sessionRows
  );

  const elapsedSec = Number(process.hrtime.bigint() - tStart) / 1e9;
  const summary = {
    experiment: "B5_exp5_chain_audit",
    toolchain: {
      solidity: "0.8.24",
      optimizer_runs: 200,
      via_ir: true,
      hardhat: "2.22.18",
      ethers: "6.13.4",
      network: "Hardhat local EDR simulated L1",
    },
    committee: { t: threshold, n_com: committee.length },
    counts: {
      function_rows: fnRows.length,
      ablation_rows: ablRows.length,
      session_scaling_rows: sessionRows.length,
    },
    elapsed_sec: Number(elapsedSec.toFixed(3)),
  };
  fs.writeFileSync(
    path.join(RESULTS_DIR, "b5_bench_summary.json"),
    JSON.stringify(summary, null, 2) + "\n",
    "utf8"
  );
  console.log(`=== [B5] Gas benchmark completed in ${elapsedSec.toFixed(2)}s ===`);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});