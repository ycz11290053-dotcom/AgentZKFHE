// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title AgentZKFHEAudit
 * @notice AgentZKFHE 1.1 on-chain deterministic audit, committee attestation,
 *         dynamic tombstone reclamation, and conflict evidence contract.
 *         Algebraic proof verification (RVSA.Verify) runs inside the committee's
 *         threshold boundary; this contract enforces public structural checks,
 *         anti-replay, coverage gating, threshold attestations, and refresh state.
 */
contract AgentZKFHEAudit {
    // 2-bit per-layer execution mode packed into uint256 modesPacked
    uint8 public constant MODE_SPARSE_SKIP = 0;
    uint8 public constant MODE_PASS_THROUGH = 1;
    uint8 public constant MODE_ASM_ADD = 2;
    uint8 public constant MODE_ASM_REFRESH = 3;

    // secp256k1 half-order for EIP-2 signature malleability check
    uint256 private constant SECP256K1_N_HALF =
        0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0;

    struct Session {
        bool exists;
        bool finalized;
        uint256 epoch;
        bytes32 catalogHash;
        bytes32 maskRoot;
        uint32 expectedBlocks;
        uint32 acceptedBlocks;
        uint32 aggregatedBlocks;
        uint8 confirmations;
        bytes32 resultDigest;
    }

    struct BlockSpec {
        bool anchored;
        uint16 expectedLayers;
        uint256 expectedModesPacked;
        bytes32 expectedRollingDigest;
        bytes32 expectedMaskHash;
        bytes32 expectedHIn;
    }

    struct BlockAuditHeader {
        bytes32 ctx;
        uint256 epoch;
        uint32 blockId;
        uint16 numLayers;
        uint256 modesPacked;
        bytes32 rollingInputDigest;
        bytes32 maskHash;
        bytes32 prevWRoot;
        bytes32 hIn;
        bytes32 rho;
        bytes32 outHash;
        bytes32 newWRoot;
    }

    // ---- Custom errors (explicit revert reasons for E6/B5 replay tests) ----
    error InvalidCommitteeConfig();
    error InvalidEpoch();
    error InvalidContext();
    error InvalidExpectedBlocks();
    error SessionAlreadyExists();
    error EpochAlreadyUsed();
    error SessionNotFound();
    error AlreadyFinalized();
    error InvalidBlockIndex();
    error DuplicateBlock();
    error BlockSpecNotAnchored();
    error BlockSpecAlreadyAnchored();
    error EpochContextMismatch();
    error MaskDigestMismatch();
    error ModeConfigMismatch();
    error PrevWRootMismatch();
    error InputRootMismatch();
    error IncompleteLayerCoverage();
    error DuplicateOrOutOfOrderLayer();
    error InvalidProofDigest();
    error NotCommitteeMember();
    error SuspendedCommitteeMember();
    error DuplicateConfirmation();
    error InconsistentConfirmation();
    error IncompleteCoverage();
    error ThresholdNotMet();
    error InsufficientCommitteeAttestations();
    error InvalidSignatureLength();
    error InvalidSignatureS();
    error InvalidSignatureV();
    error InvalidCommitteeSigner();
    error DuplicateCommitteeSigner();
    error TombstoneNotActive();
    error TombstoneNotReadyForReclaim();
    error InvalidConflictReport();
    error InvalidBadMemberSignature();

    // ---- Committee state ----
    address public immutable admin;
    uint8 public immutable threshold;
    uint8 public committeeSize;
    uint8 public activeCommitteeCount;
    mapping(address => uint8) public committeeIdx; // 1-based index; 0 = not member
    mapping(address => bool) public isSuspended;

    // ---- Session & block audit state ----
    mapping(bytes32 => Session) public sessions;
    mapping(uint256 => bytes32) public epochToCtx;
    mapping(bytes32 => mapping(uint32 => BlockSpec)) public blockSpecs;
    mapping(bytes32 => mapping(uint32 => bool)) public blockAccepted;
    mapping(bytes32 => mapping(uint32 => bytes32)) public blockOutHash;
    mapping(bytes32 => mapping(address => bool)) public committeeConfirmed;

    // ---- Cross-epoch dynamic DBCS state ----
    mapping(uint32 => bytes32) public latestWRoot;
    mapping(uint32 => mapping(uint16 => uint256)) public lastRefreshEpoch;
    mapping(uint32 => mapping(uint32 => bool)) public tombstoneActive;
    mapping(uint32 => mapping(uint32 => uint256)) public tombstoneEpoch;

    // ---- Events ----
    event SessionCreated(
        bytes32 indexed ctx,
        uint256 indexed epoch,
        bytes32 catalogHash,
        bytes32 maskRoot,
        uint32 expectedBlocks
    );
    event BlockSpecAnchored(
        bytes32 indexed ctx,
        uint32 indexed blockId,
        uint16 expectedLayers,
        bytes32 expectedHIn
    );
    event BlockAuditAccepted(
        bytes32 indexed ctx,
        uint256 indexed epoch,
        uint32 indexed blockId,
        bytes32 hIn,
        bytes32 rho,
        bytes32 outHash,
        bytes32 newWRoot,
        uint8 validAttestations
    );
    event BlockHeaderAccepted(
        bytes32 indexed ctx,
        uint32 indexed blockId,
        bytes32 hIn,
        bytes32 rho,
        bytes32 outHash
    );
    event CommitteeConfirmationRecorded(
        bytes32 indexed ctx,
        address indexed member,
        bytes32 resultDigest,
        uint8 totalConfirmations
    );
    event SessionFinalized(
        bytes32 indexed ctx,
        uint256 indexed epoch,
        bytes32 resultDigest,
        uint32 acceptedBlocks
    );
    event TombstoneRecorded(
        uint32 indexed blockId,
        uint32 indexed unitId,
        uint256 epoch
    );
    event TombstoneReclaimed(
        uint32 indexed blockId,
        uint32 indexed unitId,
        uint16 numLayers
    );
    event CommitteeMemberSuspended(
        bytes32 indexed ctx,
        uint32 indexed agentId,
        address indexed accusedMember,
        bytes32 badShareHash,
        bytes32 consensusShareHash
    );

    constructor(address[] memory initialMembers, uint8 _threshold) {
        uint256 n = initialMembers.length;
        if (n == 0 || n > 32 || _threshold == 0 || _threshold > n) {
            revert InvalidCommitteeConfig();
        }
        admin = msg.sender;
        threshold = _threshold;
        committeeSize = uint8(n);
        activeCommitteeCount = uint8(n);

        for (uint256 i = 0; i < n; ) {
            address member = initialMembers[i];
            if (member == address(0) || committeeIdx[member] != 0) {
                revert InvalidCommitteeConfig();
            }
            committeeIdx[member] = uint8(i + 1);
            unchecked {
                ++i;
            }
        }
    }

    // =========================================================================
    // Pure Digest Helpers
    // =========================================================================

    function computeBlockInputRoot(
        bytes32 ctx,
        uint32 blockId,
        bytes32 rollingInputDigest,
        bytes32 maskHash,
        uint256 modesPacked,
        bytes32 prevWRoot
    ) public pure returns (bytes32) {
        return keccak256(
            abi.encodePacked(
                ctx,
                blockId,
                rollingInputDigest,
                maskHash,
                modesPacked,
                prevWRoot
            )
        );
    }

    function computeBlockAttestationDigest(
        bytes32 ctx,
        uint256 epoch,
        uint32 blockId,
        bytes32 hIn,
        bytes32 rho,
        bytes32 outHash,
        bytes32 newWRoot,
        uint256 modesPacked
    ) public pure returns (bytes32) {
        return keccak256(
            abi.encode(
                "AGENTZKFHE_BLOCK_AUDIT_V11",
                ctx,
                epoch,
                blockId,
                hIn,
                rho,
                outHash,
                newWRoot,
                modesPacked
            )
        );
    }

    function computeShareDigest(
        bytes32 ctx,
        uint32 agentId,
        bytes32 shareHash
    ) public pure returns (bytes32) {
        return keccak256(abi.encode("AGENTZKFHE_SHARE_V11", ctx, agentId, shareHash));
    }

    function computeConflictDigest(
        bytes32 ctx,
        uint32 agentId,
        address accusedMember,
        bytes32 badShareHash,
        bytes32 consensusShareHash
    ) public pure returns (bytes32) {
        return keccak256(
            abi.encode(
                "AGENTZKFHE_CONFLICT_V11",
                ctx,
                agentId,
                accusedMember,
                badShareHash,
                consensusShareHash
            )
        );
    }

    function computeRawRollingHash(bytes32[] calldata rawHashes)
        public
        pure
        returns (bytes32 acc)
    {
        uint256 len = rawHashes.length;
        for (uint256 i = 0; i < len; ) {
            acc = keccak256(abi.encodePacked(acc, rawHashes[i]));
            unchecked {
                ++i;
            }
        }
    }

    // =========================================================================
    // 1. Session Creation & Per-Block Input Commitment Anchoring
    // =========================================================================

    /**
     * @notice Create a fresh epoch-bound audit session (164 bytes calldata,
     *         matching BioZKFHE Table VIII createSession footprint).
     */
    function createSession(
        uint256 epoch,
        bytes32 ctx,
        bytes32 catalogHash,
        bytes32 maskRoot,
        uint32 expectedBlocks
    ) external {
        if (epoch == 0) revert InvalidEpoch();
        if (ctx == bytes32(0)) revert InvalidContext();
        if (expectedBlocks == 0) revert InvalidExpectedBlocks();
        if (sessions[ctx].exists) revert SessionAlreadyExists();
        if (epochToCtx[epoch] != bytes32(0)) revert EpochAlreadyUsed();

        epochToCtx[epoch] = ctx;
        Session storage s = sessions[ctx];
        s.exists = true;
        s.epoch = epoch;
        s.catalogHash = catalogHash;
        s.maskRoot = maskRoot;
        s.expectedBlocks = expectedBlocks;

        emit SessionCreated(ctx, epoch, catalogHash, maskRoot, expectedBlocks);
    }

    /**
     * @notice Anchor deterministic expected block-level input commitment
     *         h_in_k^t derived from per-layer rolling roots, hotspot mask NTT
     *         digest, 2-bit packed layer modes, and chain-locked prevWRoot.
     */
    function anchorBlockSpec(
        bytes32 ctx,
        uint32 blockId,
        uint16 expectedLayers,
        uint256 expectedModesPacked,
        bytes32 expectedRollingDigest,
        bytes32 expectedMaskHash
    ) external {
        Session storage s = sessions[ctx];
        if (!s.exists) revert SessionNotFound();
        if (s.finalized) revert AlreadyFinalized();
        if (blockId >= s.expectedBlocks) revert InvalidBlockIndex();
        if (expectedLayers == 0 || expectedLayers > 128) {
            revert IncompleteLayerCoverage();
        }

        BlockSpec storage spec = blockSpecs[ctx][blockId];
        if (spec.anchored) revert BlockSpecAlreadyAnchored();

        bytes32 prevW = latestWRoot[blockId];
        bytes32 expectedHIn = computeBlockInputRoot(
            ctx,
            blockId,
            expectedRollingDigest,
            expectedMaskHash,
            expectedModesPacked,
            prevW
        );

        spec.anchored = true;
        spec.expectedLayers = expectedLayers;
        spec.expectedModesPacked = expectedModesPacked;
        spec.expectedRollingDigest = expectedRollingDigest;
        spec.expectedMaskHash = expectedMaskHash;
        spec.expectedHIn = expectedHIn;

        emit BlockSpecAnchored(ctx, blockId, expectedLayers, expectedHIn);
    }

    // =========================================================================
    // 2. Primary AgentZKFHE 1.1 Path: Aggregated Relay + On-Chain ECDSA Check
    // =========================================================================

    function submitBlockAuditAggregated(
        BlockAuditHeader calldata header,
        uint8[] calldata layerOrder,
        bytes[] calldata committeeSigs
    ) external {
        _verifyAndAcceptBlock(
            header,
            layerOrder,
            header.rollingInputDigest,
            committeeSigs
        );
    }

    // =========================================================================
    // 3. Ablation Path: Raw Input Hash Array (vs 1.1 Rolling Input Root)
    // =========================================================================

    function submitBlockRawHashArray(
        BlockAuditHeader calldata header,
        uint8[] calldata layerOrder,
        bytes32[] calldata rawInputHashes,
        bytes[] calldata committeeSigs
    ) external {
        bytes32 computedRolling = computeRawRollingHash(rawInputHashes);
        _verifyAndAcceptBlock(header, layerOrder, computedRolling, committeeSigs);
    }

    function _verifyAndAcceptBlock(
        BlockAuditHeader calldata header,
        uint8[] calldata layerOrder,
        bytes32 computedRollingDigest,
        bytes[] calldata committeeSigs
    ) internal {
        // Gate 1: Session validity, epoch binding, block index, anti-replay
        Session storage s = sessions[header.ctx];
        if (!s.exists) revert SessionNotFound();
        if (s.finalized) revert AlreadyFinalized();
        if (header.epoch != s.epoch) revert EpochContextMismatch();
        if (header.blockId >= s.expectedBlocks) revert InvalidBlockIndex();
        if (blockAccepted[header.ctx][header.blockId]) revert DuplicateBlock();

        // Gate 2: Input rolling root, hotspot mask digest, layer modes, prevWRoot
        BlockSpec storage spec = blockSpecs[header.ctx][header.blockId];
        if (!spec.anchored) revert BlockSpecNotAnchored();
        if (header.maskHash != spec.expectedMaskHash) revert MaskDigestMismatch();
        if (header.modesPacked != spec.expectedModesPacked) {
            revert ModeConfigMismatch();
        }
        bytes32 chainPrevW = latestWRoot[header.blockId];
        if (header.prevWRoot != chainPrevW) revert PrevWRootMismatch();

        bytes32 recomputedHIn = computeBlockInputRoot(
            header.ctx,
            header.blockId,
            computedRollingDigest,
            header.maskHash,
            header.modesPacked,
            header.prevWRoot
        );
        if (recomputedHIn != spec.expectedHIn || header.hIn != recomputedHIn) {
            revert InputRootMismatch();
        }

        // Gate 3: Canonical contiguous layer coverage 0 .. expectedLayers - 1
        uint16 expectedLayers = spec.expectedLayers;
        if (header.numLayers != expectedLayers || layerOrder.length != expectedLayers) {
            revert IncompleteLayerCoverage();
        }
        for (uint16 l = 0; l < expectedLayers; ) {
            if (layerOrder[l] != l) revert DuplicateOrOutOfOrderLayer();
            unchecked {
                ++l;
            }
        }

        // Gate 4: Non-zero descriptor batch root rho_k and output digest H(S_k)
        if (header.rho == bytes32(0) || header.outHash == bytes32(0)) {
            revert InvalidProofDigest();
        }

        // Gate 5: Threshold t-of-n distinct active committee ECDSA attestations
        bytes32 digest = computeBlockAttestationDigest(
            header.ctx,
            header.epoch,
            header.blockId,
            header.hIn,
            header.rho,
            header.outHash,
            header.newWRoot,
            header.modesPacked
        );
        uint8 validCount = _verifyQuorumSignatures(digest, committeeSigs, address(0));

        // State commit: mark block covered, lock W^t root, update refresh epochs
        blockAccepted[header.ctx][header.blockId] = true;
        blockOutHash[header.ctx][header.blockId] = header.outHash;
        s.acceptedBlocks += 1;
        s.aggregatedBlocks += 1;
        latestWRoot[header.blockId] = header.newWRoot;

        // Record refresh timestamp for any layer with 2-bit mode == MODE_ASM_REFRESH
        uint256 modes = header.modesPacked;
        for (uint16 l = 0; l < expectedLayers; ) {
            if (((modes >> (uint256(l) * 2)) & 3) == MODE_ASM_REFRESH) {
                lastRefreshEpoch[header.blockId][l] = header.epoch;
            }
            unchecked {
                ++l;
            }
        }

        emit BlockAuditAccepted(
            header.ctx,
            header.epoch,
            header.blockId,
            header.hIn,
            header.rho,
            header.outHash,
            header.newWRoot,
            validCount
        );
    }

    // =========================================================================
    // 4. BioZKFHE Table VIII Parity Path: Per-Tx Header & Committee Confirm
    // =========================================================================

    /**
     * @notice Submit a block audit header only (164 bytes calldata, matching
     *         BioZKFHE submitOpenedProofHeader).
     */
    function submitBlockHeaderOnly(
        bytes32 ctx,
        uint32 blockId,
        bytes32 hIn,
        bytes32 rho,
        bytes32 outHash
    ) external {
        Session storage s = sessions[ctx];
        if (!s.exists) revert SessionNotFound();
        if (s.finalized) revert AlreadyFinalized();
        if (blockId >= s.expectedBlocks) revert InvalidBlockIndex();
        if (blockAccepted[ctx][blockId]) revert DuplicateBlock();
        if (rho == bytes32(0) || outHash == bytes32(0)) {
            revert InvalidProofDigest();
        }

        BlockSpec storage spec = blockSpecs[ctx][blockId];
        if (spec.anchored && hIn != spec.expectedHIn) {
            revert InputRootMismatch();
        }

        blockAccepted[ctx][blockId] = true;
        blockOutHash[ctx][blockId] = outHash;
        s.acceptedBlocks += 1;

        emit BlockHeaderAccepted(ctx, blockId, hIn, rho, outHash);
    }

    /**
     * @notice Submit individual committee confirmation (68 bytes calldata,
     *         matching BioZKFHE submitCommitteeConfirmation:first/additional).
     */
    function submitCommitteeConfirmation(bytes32 ctx, bytes32 resultDigest)
        external
    {
        if (committeeIdx[msg.sender] == 0) revert NotCommitteeMember();
        if (isSuspended[msg.sender]) revert SuspendedCommitteeMember();

        Session storage s = sessions[ctx];
        if (!s.exists) revert SessionNotFound();
        if (s.finalized) revert AlreadyFinalized();
        if (committeeConfirmed[ctx][msg.sender]) revert DuplicateConfirmation();

        if (s.confirmations == 0) {
            s.resultDigest = resultDigest;
        } else if (s.resultDigest != resultDigest) {
            revert InconsistentConfirmation();
        }

        committeeConfirmed[ctx][msg.sender] = true;
        s.confirmations += 1;

        emit CommitteeConfirmationRecorded(
            ctx,
            msg.sender,
            resultDigest,
            s.confirmations
        );
    }

    /**
     * @notice Finalize a fully covered session (68 bytes calldata, matching
     *         BioZKFHE finalizeSession). Supports both aggregated-attestation
     *         sessions and individual-confirmation sessions.
     */
    function finalizeSession(bytes32 ctx, bytes32 resultDigest) external {
        Session storage s = sessions[ctx];
        if (!s.exists) revert SessionNotFound();
        if (s.finalized) revert AlreadyFinalized();
        if (s.acceptedBlocks != s.expectedBlocks) revert IncompleteCoverage();

        if (s.aggregatedBlocks == s.expectedBlocks) {
            s.resultDigest = resultDigest;
        } else {
            if (s.confirmations < threshold) revert ThresholdNotMet();
            if (s.resultDigest != resultDigest) revert InconsistentConfirmation();
        }

        s.finalized = true;
        emit SessionFinalized(ctx, s.epoch, resultDigest, s.acceptedBlocks);
    }

    // =========================================================================
    // 5. Dynamic Tombstone Tracking & Cross-Layer Reclamation Gate (v1.1)
    // =========================================================================

    function recordTombstone(uint32 blockId, uint32 unitId, uint256 epoch)
        external
    {
        if (epoch == 0) revert InvalidEpoch();
        tombstoneActive[blockId][unitId] = true;
        tombstoneEpoch[blockId][unitId] = epoch;
        emit TombstoneRecorded(blockId, unitId, epoch);
    }

    /**
     * @notice Exact v1.1 reclamation condition:
     *         min_{0 <= l < numLayers} lastRefreshEpoch[blockId][l] > t_tomb
     */
    function canReclaimTombstone(
        uint32 blockId,
        uint32 unitId,
        uint16 numLayers
    ) public view returns (bool) {
        if (!tombstoneActive[blockId][unitId] || numLayers == 0) {
            return false;
        }
        uint256 tTomb = tombstoneEpoch[blockId][unitId];
        for (uint16 l = 0; l < numLayers; ) {
            if (lastRefreshEpoch[blockId][l] <= tTomb) {
                return false;
            }
            unchecked {
                ++l;
            }
        }
        return true;
    }

    function reclaimTombstone(
        uint32 blockId,
        uint32 unitId,
        uint16 numLayers
    ) external {
        if (!tombstoneActive[blockId][unitId]) revert TombstoneNotActive();
        if (!canReclaimTombstone(blockId, unitId, numLayers)) {
            revert TombstoneNotReadyForReclaim();
        }
        tombstoneActive[blockId][unitId] = false;
        tombstoneEpoch[blockId][unitId] = 0;
        emit TombstoneReclaimed(blockId, unitId, numLayers);
    }

    // =========================================================================
    // 6. Lightweight Cryptographic Conflict Evidence (No Staking / No ETH)
    // =========================================================================

    /**
     * @notice Pure-audit cryptographic evidence for Route 1 share poisoning:
     *         verifies the accused member's signature on badShareHash plus
     *         at least t honest committee attestations, then suspends member.
     */
    function reportShareConflict(
        bytes32 ctx,
        uint32 agentId,
        address accusedMember,
        bytes32 badShareHash,
        bytes32 consensusShareHash,
        bytes calldata badMemberSig,
        bytes[] calldata honestSigs
    ) external {
        if (!sessions[ctx].exists) revert SessionNotFound();
        if (committeeIdx[accusedMember] == 0) revert NotCommitteeMember();
        if (isSuspended[accusedMember]) revert SuspendedCommitteeMember();
        if (badShareHash == bytes32(0) || badShareHash == consensusShareHash) {
            revert InvalidConflictReport();
        }

        bytes32 shareDigest = computeShareDigest(ctx, agentId, badShareHash);
        address recoveredAccused = _recoverEthSigner(shareDigest, badMemberSig);
        if (recoveredAccused != accusedMember) {
            revert InvalidBadMemberSignature();
        }

        bytes32 conflictDigest = computeConflictDigest(
            ctx,
            agentId,
            accusedMember,
            badShareHash,
            consensusShareHash
        );
        _verifyQuorumSignatures(conflictDigest, honestSigs, accusedMember);

        isSuspended[accusedMember] = true;
        activeCommitteeCount -= 1;

        emit CommitteeMemberSuspended(
            ctx,
            agentId,
            accusedMember,
            badShareHash,
            consensusShareHash
        );
    }

    // =========================================================================
    // Internal ECDSA Quorum Verification
    // =========================================================================

    function _verifyQuorumSignatures(
        bytes32 rawDigest,
        bytes[] calldata sigs,
        address excludedMember
    ) internal view returns (uint8 validCount) {
        uint256 nSigs = sigs.length;
        if (nSigs < threshold) revert InsufficientCommitteeAttestations();

        uint256 seenMask = 0;
        for (uint256 i = 0; i < nSigs; ) {
            address signer = _recoverEthSigner(rawDigest, sigs[i]);
            uint8 idx = committeeIdx[signer];
            if (idx == 0 || signer == excludedMember) {
                revert InvalidCommitteeSigner();
            }
            if (isSuspended[signer]) {
                revert SuspendedCommitteeMember();
            }
            uint256 bit = uint256(1) << idx;
            if ((seenMask & bit) != 0) {
                revert DuplicateCommitteeSigner();
            }
            seenMask |= bit;
            unchecked {
                ++validCount;
                ++i;
            }
        }

        if (validCount < threshold) revert InsufficientCommitteeAttestations();
    }

    function _recoverEthSigner(bytes32 rawDigest, bytes calldata sig)
        internal
        pure
        returns (address)
    {
        if (sig.length != 65) revert InvalidSignatureLength();

        bytes32 r;
        bytes32 s;
        uint8 v;
        assembly {
            r := calldataload(sig.offset)
            s := calldataload(add(sig.offset, 32))
            v := byte(0, calldataload(add(sig.offset, 64)))
        }
        if (v < 27) v += 27;
        if (v != 27 && v != 28) revert InvalidSignatureV();
        if (uint256(s) > SECP256K1_N_HALF) revert InvalidSignatureS();

        bytes32 ethSignedHash = keccak256(
            abi.encodePacked("\x19Ethereum Signed Message:\n32", rawDigest)
        );
        address signer = ecrecover(ethSignedHash, v, r, s);
        if (signer == address(0)) revert InvalidCommitteeSigner();
        return signer;
    }
}