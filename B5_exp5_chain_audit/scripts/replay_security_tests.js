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

function ensureDir(dir) {
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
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

async function deployFreshAudit(committeeAddrs, threshold) {
  const Factory = await ethers.getContractFactory("AgentZKFHEAudit");
  const audit = await Factory.deploy(committeeAddrs, threshold);
  await audit.waitForDeployment();
  return audit;
}

function extractRevertName(err, iface) {
  const candidates = [err && err.data, err && err.error && err.error.data, err && err.info && err.info.error && err.info.error.data];
  for (const data of candidates) {
    if (typeof data === "string" && data.startsWith("0x") && data.length >= 10) {
      try {
        const parsed = iface.parseError(data);
        if (parsed && parsed.name) return parsed.name;
      } catch (_) {}
    }
  }
  const msg = String((err && (err.shortMessage || err.message)) || err);
  const m = msg.match(/custom error '([A-Za-z0-9_]+)\(/);
  if (m) return m[1];
  return msg.slice(0, 120);
}

async function prepareAnchoredBlock(audit, committee, opts) {
  const {
    ctx,
    epoch,
    blockId,
    modes,
    rawInputHashes,
    maskHash,
    prevWRoot,
    rho,
    outHash,
    newWRoot,
    signers = committee.slice(0, 3),
    anchor = true,
  } = opts;

  const numLayers = modes.length;
  const modesPacked = packModes(modes);
  const layerOrder = Array.from({ length: numLayers }, (_, i) => i);
  const rollingDigest = computeRollingDigestJs(rawInputHashes);
  const hIn = computeBlockInputRootJs(ctx, blockId, rollingDigest, maskHash, modesPacked, prevWRoot);

  if (anchor) {
    await (await audit.anchorBlockSpec(ctx, blockId, numLayers, modesPacked, rollingDigest, maskHash)).wait();
  }

  const attDigest = computeBlockAttestationDigestJs(
    ctx,
    epoch,
    blockId,
    hIn,
    rho,
    outHash,
    newWRoot,
    modesPacked
  );
  const sigs = await Promise.all(signers.map((s) => signDigest(s, attDigest)));

  const header = {
    ctx,
    epoch,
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
  return { header, layerOrder, sigs, attDigest, rollingDigest, hIn };
}

async function main() {
  ensureDir(RESULTS_DIR);
  const signers = await ethers.getSigners();
  const committee = signers.slice(1, 6); // 5 committee members (t=3, n=5)
  const committeeAddrs = committee.map((s) => s.address);
  const threshold = 3;
  const relayer = signers[6];
  const outsider = signers[7];

  const rows = [];

  async function runExpectRevert(meta, audit, fn) {
    const t0 = process.hrtime.bigint();
    let observed = "accept";
    let errCode = "NONE";
    try {
      const tx = await fn();
      await tx.wait();
    } catch (err) {
      observed = "reject";
      errCode = extractRevertName(err, audit.interface);
    }
    const runtimeMs = Number(process.hrtime.bigint() - t0) / 1e6;
    const pass = observed === "reject" && errCode === meta.expected_error;
    rows.push({
      test_id: meta.test_id,
      attack_class: meta.attack_class,
      attack_case: meta.attack_case,
      bound_value_violated: meta.bound_value_violated,
      expected: "reject",
      observed,
      rejection_gate: meta.rejection_gate,
      expected_error: meta.expected_error,
      observed_error: errCode,
      runtime_ms: runtimeMs.toFixed(3),
      classification: "MeasuredOnChainEVMRevert",
      pass: pass ? "true" : "false",
    });
    console.log(
      `  [${pass ? "PASS" : "FAIL"}] ${meta.test_id} (${meta.attack_class}): ${meta.attack_case} -> ${errCode} (${runtimeMs.toFixed(2)} ms)`
    );
    if (!pass) {
      throw new Error(
        `Test ${meta.test_id} failed: expected revert ${meta.expected_error}, got observed=${observed} err=${errCode}`
      );
    }
  }

  async function runExpectAccept(meta, fn) {
    const t0 = process.hrtime.bigint();
    let observed = "reject";
    let errCode = "NONE";
    try {
      const tx = await fn();
      await tx.wait();
      observed = "accept";
    } catch (err) {
      errCode = String(err.shortMessage || err.message).slice(0, 120);
    }
    const runtimeMs = Number(process.hrtime.bigint() - t0) / 1e6;
    const pass = observed === "accept";
    rows.push({
      test_id: meta.test_id,
      attack_class: meta.attack_class,
      attack_case: meta.attack_case,
      bound_value_violated: meta.bound_value_violated,
      expected: "accept",
      observed,
      rejection_gate: meta.rejection_gate,
      expected_error: "NONE",
      observed_error: errCode,
      runtime_ms: runtimeMs.toFixed(3),
      classification: "MeasuredOnChainEVMReceipt",
      pass: pass ? "true" : "false",
    });
    console.log(
      `  [${pass ? "PASS" : "FAIL"}] ${meta.test_id} (${meta.attack_class}): ${meta.attack_case} -> ${observed} (${runtimeMs.toFixed(2)} ms)`
    );
    if (!pass) {
      throw new Error(`Test ${meta.test_id} expected accept, got error: ${errCode}`);
    }
  }

  console.log("=== [B5] Running 5-Class Malicious Attack Replay & Boundary Suite on Hardhat EVM ===");

  // =========================================================================
  // Class 1: Omitting feature piece / omitting DeltaW / dropping prevWRoot
  // =========================================================================
  {
    const audit = await deployFreshAudit(committeeAddrs, threshold);
    const ctx = hashTag("atk1_ctx_e1");
    await (await audit.createSession(1, ctx, hashTag("atk1_cat"), hashTag("atk1_mroot"), 2)).wait();
    const rawPieces = [hashTag("X_hub_0"), hashTag("X_piece_3"), hashTag("W_init_0"), hashTag("W_init_1")];
    const pkg = await prepareAnchoredBlock(audit, committee, {
      ctx,
      epoch: 1,
      blockId: 0,
      modes: [MODE_ASM_ADD, MODE_ASM_ADD],
      rawInputHashes: rawPieces,
      maskHash: hashTag("eta_M_00"),
      prevWRoot: ethers.ZeroHash,
      rho: hashTag("rho_atk1_b0"),
      outHash: hashTag("out_atk1_b0"),
      newWRoot: hashTag("W_e1_b0"),
    });

    // T01: Omit X_piece_3 from rawInputHashes (rolling input root changes)
    const droppedRolling = computeRollingDigestJs([rawPieces[0], rawPieces[2], rawPieces[3]]);
    const forgedHdr1 = { ...pkg.header, rollingInputDigest: droppedRolling };
    await runExpectRevert(
      {
        test_id: "B5-A1a",
        attack_class: "Attack1_OmitInput",
        attack_case: "omit agent feature piece or DeltaW from layer rolling root",
        bound_value_violated: "h_in_k^t / R_{X,k,l}^t",
        rejection_gate: "Gate2_InputRootBinding",
        expected_error: "InputRootMismatch",
      },
      audit,
      () => audit.connect(relayer).submitBlockAuditAggregated(forgedHdr1, pkg.layerOrder, pkg.sigs)
    );

    // Commit epoch 1 honestly so latestWRoot[0] becomes W_e1_b0, then test dropping prevWRoot in epoch 2
    await (await audit.connect(relayer).submitBlockAuditAggregated(pkg.header, pkg.layerOrder, pkg.sigs)).wait();
    const pkgB1 = await prepareAnchoredBlock(audit, committee, {
      ctx,
      epoch: 1,
      blockId: 1,
      modes: [MODE_ASM_ADD, MODE_PASS_THROUGH],
      rawInputHashes: [hashTag("b1_x"), hashTag("b1_w")],
      maskHash: hashTag("eta_M_10"),
      prevWRoot: ethers.ZeroHash,
      rho: hashTag("rho_atk1_b1"),
      outHash: hashTag("out_atk1_b1"),
      newWRoot: hashTag("W_e1_b1"),
    });
    await (await audit.connect(relayer).submitBlockAuditAggregated(pkgB1.header, pkgB1.layerOrder, pkgB1.sigs)).wait();
    await (await audit.finalizeSession(ctx, hashTag("res_atk1_e1"))).wait();

    // Epoch 2: prover tries to drop historical W^t (claims prevWRoot = 0 instead of W_e1_b0)
    const ctx2 = hashTag("atk1_ctx_e2");
    await (await audit.createSession(2, ctx2, hashTag("atk1_cat2"), hashTag("atk1_mroot2"), 1)).wait();
    const pkg2 = await prepareAnchoredBlock(audit, committee, {
      ctx: ctx2,
      epoch: 2,
      blockId: 0,
      modes: [MODE_ASM_ADD, MODE_SPARSE_SKIP],
      rawInputHashes: [hashTag("dW_0")],
      maskHash: hashTag("eta_M_00_e2"),
      prevWRoot: hashTag("W_e1_b0"),
      rho: hashTag("rho_atk1_e2"),
      outHash: hashTag("out_atk1_e2"),
      newWRoot: hashTag("W_e2_b0"),
    });
    const dropPrevHdr = { ...pkg2.header, prevWRoot: ethers.ZeroHash };
    await runExpectRevert(
      {
        test_id: "B5-A1b",
        attack_class: "Attack1_OmitInput",
        attack_case: "drop previous epoch weight root prevWRoot during incremental update",
        bound_value_violated: "latestWRoot[b]",
        rejection_gate: "Gate2_PrevWRootBinding",
        expected_error: "PrevWRootMismatch",
      },
      audit,
      () => audit.connect(relayer).submitBlockAuditAggregated(dropPrevHdr, pkg2.layerOrder, pkg2.sigs)
    );
  }

  // =========================================================================
  // Class 2: Tampering with hotspot plaintext mask M (zeroing out a slot)
  // =========================================================================
  {
    const audit = await deployFreshAudit(committeeAddrs, threshold);
    const ctx = hashTag("atk2_ctx_e1");
    await (await audit.createSession(1, ctx, hashTag("atk2_cat"), hashTag("atk2_mroot"), 1)).wait();
    const pkg = await prepareAnchoredBlock(audit, committee, {
      ctx,
      epoch: 1,
      blockId: 0,
      modes: [MODE_ASM_ADD, MODE_ASM_ADD],
      rawInputHashes: [hashTag("X_hub_0"), hashTag("X_piece_3")],
      maskHash: hashTag("honest_NTT_M_00"),
      prevWRoot: ethers.ZeroHash,
      rho: hashTag("rho_atk2"),
      outHash: hashTag("out_atk2"),
      newWRoot: hashTag("W_atk2"),
    });
    const tamperedMaskHdr = { ...pkg.header, maskHash: hashTag("tampered_zeroed_NTT_M_00") };
    await runExpectRevert(
      {
        test_id: "B5-A2",
        attack_class: "Attack2_TamperMask",
        attack_case: "silently alter hotspot plaintext mask M_{0,0} NTT digest",
        bound_value_violated: "eta_{M,k,l}^t in ctx",
        rejection_gate: "Gate2_HotspotMaskBinding",
        expected_error: "MaskDigestMismatch",
      },
      audit,
      () => audit.connect(relayer).submitBlockAuditAggregated(tamperedMaskHdr, pkg.layerOrder, pkg.sigs)
    );
  }

  // =========================================================================
  // Class 3: Arithmetic forgery (cannot collect t honest committee signatures)
  // =========================================================================
  {
    const audit = await deployFreshAudit(committeeAddrs, threshold);
    const ctx = hashTag("atk3_ctx_e1");
    await (await audit.createSession(1, ctx, hashTag("atk3_cat"), hashTag("atk3_mroot"), 1)).wait();
    const pkg = await prepareAnchoredBlock(audit, committee, {
      ctx,
      epoch: 1,
      blockId: 0,
      modes: [MODE_ASM_ADD, MODE_ASM_ADD],
      rawInputHashes: [hashTag("x3"), hashTag("w3")],
      maskHash: hashTag("m3"),
      prevWRoot: ethers.ZeroHash,
      rho: hashTag("rho_atk3"),
      outHash: hashTag("forged_S_0"),
      newWRoot: hashTag("W_atk3"),
      signers: [committee[0], committee[1]], // Only t-1=2 colluding signatures
    });

    // T04: Sub-threshold collusion (< t signatures)
    await runExpectRevert(
      {
        test_id: "B5-A3a",
        attack_class: "Attack3_ArithForgery",
        attack_case: "forged arithmetic output backed by only t-1=2 colluding committee signatures",
        bound_value_violated: "committee quorum t=3",
        rejection_gate: "Gate5_ThresholdQuorum",
        expected_error: "InsufficientCommitteeAttestations",
      },
      audit,
      () => audit.connect(relayer).submitBlockAuditAggregated(pkg.header, pkg.layerOrder, pkg.sigs)
    );

    // T05: Outsider / forged 3rd signature added to reach count 3
    const outsiderSig = await signDigest(outsider, pkg.attDigest);
    await runExpectRevert(
      {
        test_id: "B5-A3b",
        attack_class: "Attack3_ArithForgery",
        attack_case: "forged arithmetic output padded with non-committee outsider signature",
        bound_value_violated: "committee roster / ECDSA signer",
        rejection_gate: "Gate5_ECDSASignerCheck",
        expected_error: "InvalidCommitteeSigner",
      },
      audit,
      () =>
        audit
          .connect(relayer)
          .submitBlockAuditAggregated(pkg.header, pkg.layerOrder, [...pkg.sigs, outsiderSig])
    );
  }

  // =========================================================================
  // Class 4: Layer omission or duplicate layer in vertical accumulation
  // =========================================================================
  {
    const audit = await deployFreshAudit(committeeAddrs, threshold);
    const ctx = hashTag("atk4_ctx_e1");
    await (await audit.createSession(1, ctx, hashTag("atk4_cat"), hashTag("atk4_mroot"), 1)).wait();
    const pkg = await prepareAnchoredBlock(audit, committee, {
      ctx,
      epoch: 1,
      blockId: 0,
      modes: [MODE_ASM_ADD, MODE_ASM_ADD, MODE_ASM_ADD],
      rawInputHashes: [hashTag("x4"), hashTag("w4")],
      maskHash: hashTag("m4"),
      prevWRoot: ethers.ZeroHash,
      rho: hashTag("rho_atk4"),
      outHash: hashTag("out_atk4"),
      newWRoot: hashTag("W_atk4"),
    });

    // T06: Omit layer 2 (only submit layers [0, 1])
    await runExpectRevert(
      {
        test_id: "B5-A4a",
        attack_class: "Attack4_LayerOmitDup",
        attack_case: "omit layer 2 in vertical block accumulation (layers [0,1] for H=3)",
        bound_value_violated: "expectedLayers H_k",
        rejection_gate: "Gate3_LayerCoverage",
        expected_error: "IncompleteLayerCoverage",
      },
      audit,
      () => audit.connect(relayer).submitBlockAuditAggregated(pkg.header, [0, 1], pkg.sigs)
    );

    // T07: Duplicate layer 0 ([0, 0, 2] instead of [0, 1, 2])
    await runExpectRevert(
      {
        test_id: "B5-A4b",
        attack_class: "Attack4_LayerOmitDup",
        attack_case: "double-add layer 0 / drop layer 1 in vertical accumulation ([0,0,2])",
        bound_value_violated: "canonical layer order 0..H_k-1",
        rejection_gate: "Gate3_CanonicalLayerOrder",
        expected_error: "DuplicateOrOutOfOrderLayer",
      },
      audit,
      () => audit.connect(relayer).submitBlockAuditAggregated(pkg.header, [0, 0, 2], pkg.sigs)
    );
  }

  // =========================================================================
  // Class 5: Cross-epoch replay & cross-bucket proof splicing
  // =========================================================================
  {
    const audit = await deployFreshAudit(committeeAddrs, threshold);
    const ctx1 = hashTag("atk5_ctx_e1");
    await (await audit.createSession(1, ctx1, hashTag("atk5_cat1"), hashTag("atk5_mr1"), 2)).wait();
    const pkgE1B0 = await prepareAnchoredBlock(audit, committee, {
      ctx: ctx1,
      epoch: 1,
      blockId: 0,
      modes: [MODE_ASM_ADD, MODE_ASM_ADD],
      rawInputHashes: [hashTag("e1_b0")],
      maskHash: hashTag("e1_m0"),
      prevWRoot: ethers.ZeroHash,
      rho: hashTag("rho_e1_b0"),
      outHash: hashTag("out_e1_b0"),
      newWRoot: hashTag("W_e1_b0"),
    });
    const pkgE1B1 = await prepareAnchoredBlock(audit, committee, {
      ctx: ctx1,
      epoch: 1,
      blockId: 1,
      modes: [MODE_ASM_ADD, MODE_PASS_THROUGH],
      rawInputHashes: [hashTag("e1_b1")],
      maskHash: hashTag("e1_m1"),
      prevWRoot: ethers.ZeroHash,
      rho: hashTag("rho_e1_b1"),
      outHash: hashTag("out_e1_b1"),
      newWRoot: hashTag("W_e1_b1"),
    });

    // T08: Cross-bucket splicing — splice block 1's rho_1 & sigs onto block 0's header
    const splicedHdr = { ...pkgE1B0.header, rho: pkgE1B1.header.rho };
    await runExpectRevert(
      {
        test_id: "B5-A5a",
        attack_class: "Attack5_ReplaySplice",
        attack_case: "splice descriptor batch root rho_1 from block 1 into block 0 submission",
        bound_value_violated: "blockId / rho_k attestation binding",
        rejection_gate: "Gate4_5_BatchRootBinding",
        expected_error: "InvalidCommitteeSigner",
      },
      audit,
      () => audit.connect(relayer).submitBlockAuditAggregated(splicedHdr, pkgE1B0.layerOrder, pkgE1B0.sigs)
    );

    // Finalize epoch 1, open epoch 2, then try replaying epoch 1's valid proof header under epoch 2 ctx
    await (await audit.connect(relayer).submitBlockAuditAggregated(pkgE1B0.header, pkgE1B0.layerOrder, pkgE1B0.sigs)).wait();
    await (await audit.connect(relayer).submitBlockAuditAggregated(pkgE1B1.header, pkgE1B1.layerOrder, pkgE1B1.sigs)).wait();
    await (await audit.finalizeSession(ctx1, hashTag("res_atk5_e1"))).wait();

    const ctx2 = hashTag("atk5_ctx_e2");
    await (await audit.createSession(2, ctx2, hashTag("atk5_cat2"), hashTag("atk5_mr2"), 2)).wait();
    const replayedEpochHdr = { ...pkgE1B0.header, ctx: ctx2 }; // still carries epoch=1
    await runExpectRevert(
      {
        test_id: "B5-A5b",
        attack_class: "Attack5_ReplaySplice",
        attack_case: "replay valid epoch-1 proof header and signatures in epoch-2 session",
        bound_value_violated: "ctx / epoch binding",
        rejection_gate: "Gate1_AntiReplayEpoch",
        expected_error: "EpochContextMismatch",
      },
      audit,
      () => audit.connect(relayer).submitBlockAuditAggregated(replayedEpochHdr, pkgE1B0.layerOrder, pkgE1B0.sigs)
    );
  }

  // =========================================================================
  // BioZKFHE E2 / E6 Structural Boundary Checks
  // =========================================================================
  {
    const audit = await deployFreshAudit(committeeAddrs, threshold);
    const ctx = hashTag("bnd_ctx_e1");
    await (await audit.createSession(1, ctx, hashTag("bnd_cat"), hashTag("bnd_mr"), 2)).wait();

    const pkg0 = await prepareAnchoredBlock(audit, committee, {
      ctx,
      epoch: 1,
      blockId: 0,
      modes: [MODE_ASM_ADD, MODE_ASM_ADD],
      rawInputHashes: [hashTag("bnd_0")],
      maskHash: hashTag("bnd_m0"),
      prevWRoot: ethers.ZeroHash,
      rho: hashTag("bnd_rho0"),
      outHash: hashTag("bnd_out0"),
      newWRoot: hashTag("bnd_w0"),
    });

    // T09: Duplicate signer inside same aggregated signature array
    await runExpectRevert(
      {
        test_id: "B5-B1",
        attack_class: "Boundary_Quorum",
        attack_case: "repeat same committee member signature twice to inflate quorum",
        bound_value_violated: "distinct committee signers",
        rejection_gate: "Gate5_DuplicateSigner",
        expected_error: "DuplicateCommitteeSigner",
      },
      audit,
      () =>
        audit
          .connect(relayer)
          .submitBlockAuditAggregated(pkg0.header, pkg0.layerOrder, [pkg0.sigs[0], pkg0.sigs[0], pkg0.sigs[1]])
    );

    // Accept block 0 legitimately
    await (await audit.connect(relayer).submitBlockAuditAggregated(pkg0.header, pkg0.layerOrder, pkg0.sigs)).wait();

    // T10: Duplicate block index within same session
    await runExpectRevert(
      {
        test_id: "B5-B2",
        attack_class: "Boundary_Coverage",
        attack_case: "submit duplicate block index 0 within same session",
        bound_value_violated: "blockAccepted[ctx][0]",
        rejection_gate: "Gate1_DuplicateBlock",
        expected_error: "DuplicateBlock",
      },
      audit,
      () => audit.connect(relayer).submitBlockAuditAggregated(pkg0.header, pkg0.layerOrder, pkg0.sigs)
    );

    // T11: Finalize before all expected blocks are covered
    await runExpectRevert(
      {
        test_id: "B5-B3",
        attack_class: "Boundary_Coverage",
        attack_case: "attempt finalizeSession with only 1 of 2 blocks accepted",
        bound_value_violated: "acceptedBlocks == expectedBlocks",
        rejection_gate: "CoverageGate",
        expected_error: "IncompleteCoverage",
      },
      audit,
      () => audit.finalizeSession(ctx, hashTag("bnd_res"))
    );

    // Parity path inconsistent confirmation test
    const ctxPar = hashTag("bnd_par_ctx_e2");
    await (await audit.createSession(2, ctxPar, hashTag("bnd_cat2"), hashTag("bnd_mr2"), 1)).wait();
    await (await audit.submitBlockHeaderOnly(ctxPar, 0, hashTag("ph"), hashTag("pr"), hashTag("po"))).wait();
    await (await audit.connect(committee[0]).submitCommitteeConfirmation(ctxPar, hashTag("honest_y"))).wait();

    // T12: Inconsistent committee confirmation digest
    await runExpectRevert(
      {
        test_id: "B5-B4",
        attack_class: "Boundary_Quorum",
        attack_case: "committee member confirms conflicting decrypted result digest",
        bound_value_violated: "session.resultDigest consistency",
        rejection_gate: "CommitteeConsistencyCheck",
        expected_error: "InconsistentConfirmation",
      },
      audit,
      () => audit.connect(committee[1]).submitCommitteeConfirmation(ctxPar, hashTag("forged_y"))
    );
  }

  // =========================================================================
  // AgentZKFHE 1.1 Small-Example Cross-Layer Tombstone Boundary (t -> t+1 -> t+2 -> t+3)
  // =========================================================================
  {
    const audit = await deployFreshAudit(committeeAddrs, threshold);

    // Epoch 1 (t): Block 0 initialized with 2 layers (both refreshed at epoch 1)
    const ctx1 = hashTag("tomb_e1");
    await (await audit.createSession(1, ctx1, hashTag("tc1"), hashTag("tm1"), 1)).wait();
    const p1 = await prepareAnchoredBlock(audit, committee, {
      ctx: ctx1,
      epoch: 1,
      blockId: 0,
      modes: [MODE_ASM_REFRESH, MODE_ASM_REFRESH],
      rawInputHashes: [hashTag("t1_init")],
      maskHash: hashTag("t1_m"),
      prevWRoot: ethers.ZeroHash,
      rho: hashTag("t1_rho"),
      outHash: hashTag("t1_out"),
      newWRoot: hashTag("t1_w"),
    });
    await (await audit.connect(relayer).submitBlockAuditAggregated(p1.header, p1.layerOrder, p1.sigs)).wait();
    await (await audit.finalizeSession(ctx1, hashTag("t1_res"))).wait();

    // Epoch 2 (t+1): Agent 2 migrates out of Block 0 Unit 2 -> tombstone recorded at t_tomb = 2
    await (await audit.recordTombstone(0, 2, 2)).wait();

    // Epoch 3 (t+2): Only Layer 0 triggers ASM_REFRESH; Layer 1 remains SPARSE_SKIP (stale [2,4] residue!)
    const ctx3 = hashTag("tomb_e3");
    await (await audit.createSession(3, ctx3, hashTag("tc3"), hashTag("tm3"), 1)).wait();
    const p3 = await prepareAnchoredBlock(audit, committee, {
      ctx: ctx3,
      epoch: 3,
      blockId: 0,
      modes: [MODE_ASM_REFRESH, MODE_SPARSE_SKIP],
      rawInputHashes: [hashTag("t3_fresh_l0")],
      maskHash: hashTag("t3_m"),
      prevWRoot: hashTag("t1_w"),
      rho: hashTag("t3_rho"),
      outHash: hashTag("t3_out"),
      newWRoot: hashTag("t3_w"),
    });
    await (await audit.connect(relayer).submitBlockAuditAggregated(p3.header, p3.layerOrder, p3.sigs)).wait();
    await (await audit.finalizeSession(ctx3, hashTag("t3_res"))).wait();

    // T13: Premature tombstone reclamation MUST REVERT (layer 1 lastRefreshEpoch=1 <= t_tomb=2)
    await runExpectRevert(
      {
        test_id: "B5-D1",
        attack_class: "Dynamic_Tombstone",
        attack_case: "premature tombstone reclaim when layer 0 refreshed at t+2 but layer 1 still unrefreshed",
        bound_value_violated: "min_l lastRefreshEpoch[0][l] > t_tomb",
        rejection_gate: "CrossLayerTombstoneGate",
        expected_error: "TombstoneNotReadyForReclaim",
      },
      audit,
      () => audit.reclaimTombstone(0, 2, 2)
    );

    // Epoch 4 (t+3): Layer 1 refreshes -> now min(3, 4) = 3 > t_tomb = 2
    const ctx4 = hashTag("tomb_e4");
    await (await audit.createSession(4, ctx4, hashTag("tc4"), hashTag("tm4"), 1)).wait();
    const p4 = await prepareAnchoredBlock(audit, committee, {
      ctx: ctx4,
      epoch: 4,
      blockId: 0,
      modes: [MODE_ASM_ADD, MODE_ASM_REFRESH],
      rawInputHashes: [hashTag("t4_fresh_l1")],
      maskHash: hashTag("t4_m"),
      prevWRoot: hashTag("t3_w"),
      rho: hashTag("t4_rho"),
      outHash: hashTag("t4_out"),
      newWRoot: hashTag("t4_w"),
    });
    await (await audit.connect(relayer).submitBlockAuditAggregated(p4.header, p4.layerOrder, p4.sigs)).wait();
    await (await audit.finalizeSession(ctx4, hashTag("t4_res"))).wait();

    // T14: Safe reclamation after all layers refreshed > t_tomb MUST SUCCEED
    await runExpectAccept(
      {
        test_id: "B5-D2",
        attack_class: "Dynamic_Tombstone",
        attack_case: "safe tombstone reclaim after both layers refreshed strictly after t_tomb",
        bound_value_violated: "min(3,4) > 2 satisfied",
        rejection_gate: "CrossLayerTombstoneGate",
      },
      () => audit.reclaimTombstone(0, 2, 2)
    );
  }

  // =========================================================================
  // Route 1 Bad-Committee Poisoning Evidence & Revocation Enforcement
  // =========================================================================
  {
    const audit = await deployFreshAudit(committeeAddrs, threshold);
    const ctx = hashTag("r1_poison_ctx");
    await (await audit.createSession(1, ctx, hashTag("r1_cat"), hashTag("r1_mr"), 1)).wait();

    const badMember = committee[4];
    const badShareHash = hashTag("poisoned_share_P5");
    const consensusHash = hashTag("consensus_share_honest");
    const badSig = await signDigest(badMember, computeShareDigestJs(ctx, 3, badShareHash));
    const confDigest = computeConflictDigestJs(ctx, 3, badMember.address, badShareHash, consensusHash);
    const honestSigs = await Promise.all([
      signDigest(committee[0], confDigest),
      signDigest(committee[1], confDigest),
      signDigest(committee[2], confDigest),
    ]);

    // T15: Valid conflict report suspends P5
    await runExpectAccept(
      {
        test_id: "B5-R1",
        attack_class: "Route1_PoisonAudit",
        attack_case: "record Route 1 share-poisoning evidence (accused sig + 3 honest sigs) and suspend P5",
        bound_value_violated: "accused share sig + quorum conflict sigs",
        rejection_gate: "PureAuditConflictGate",
      },
      () =>
        audit.reportShareConflict(ctx, 3, badMember.address, badShareHash, consensusHash, badSig, honestSigs)
    );

    // T16: Suspended P5 attempts to sign a block attestation -> REJECT
    const pkgAfter = await prepareAnchoredBlock(audit, committee, {
      ctx,
      epoch: 1,
      blockId: 0,
      modes: [MODE_ASM_ADD],
      rawInputHashes: [hashTag("after_rev")],
      maskHash: hashTag("after_m"),
      prevWRoot: ethers.ZeroHash,
      rho: hashTag("after_rho"),
      outHash: hashTag("after_out"),
      newWRoot: hashTag("after_w"),
      signers: [committee[0], committee[1], badMember],
    });
    await runExpectRevert(
      {
        test_id: "B5-R2",
        attack_class: "Route1_PoisonAudit",
        attack_case: "suspended committee member P5 attempts to co-sign subsequent block attestation",
        bound_value_violated: "isSuspended[P5] == true",
        rejection_gate: "Gate5_SuspendedMemberCheck",
        expected_error: "SuspendedCommitteeMember",
      },
      audit,
      () => audit.connect(relayer).submitBlockAuditAggregated(pkgAfter.header, pkgAfter.layerOrder, pkgAfter.sigs)
    );
  }

  writeCsv(
    path.join(RESULTS_DIR, "b5_attack_replay_tests.csv"),
    [
      "test_id",
      "attack_class",
      "attack_case",
      "bound_value_violated",
      "expected",
      "observed",
      "rejection_gate",
      "expected_error",
      "observed_error",
      "runtime_ms",
      "classification",
      "pass",
    ],
    rows
  );

  const rejectCases = rows.filter((r) => r.expected === "reject");
  const rejectPassed = rejectCases.filter((r) => r.pass === "true");
  const allPassed = rows.every((r) => r.pass === "true");

  const summary = {
    experiment: "B5_attack_replay_suite",
    tests_total: rows.length,
    tests_passed: rows.filter((r) => r.pass === "true").length,
    attack_and_boundary_reject_total: rejectCases.length,
    attack_and_boundary_reject_passed: rejectPassed.length,
    rejection_rate_pct: Number(((rejectPassed.length / rejectCases.length) * 100).toFixed(2)),
    all_passed: allPassed,
  };
  fs.writeFileSync(
    path.join(RESULTS_DIR, "b5_replay_summary.json"),
    JSON.stringify(summary, null, 2) + "\n",
    "utf8"
  );

  console.log(
    `=== [B5] Replay suite finished: ${summary.tests_passed}/${summary.tests_total} passed (rejections: ${summary.attack_and_boundary_reject_passed}/${summary.attack_and_boundary_reject_total} = ${summary.rejection_rate_pct}%) ===`
  );
  if (!allPassed) process.exitCode = 1;
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});