// FOV_align.ijm  -  ImageJ/Fiji macro (ImageJ 1.53 or newer)
//
// Puts you back on the same FOV (x, y and z) every 2p session (Bruker / Prairie View).
// Same method and same calibration file as fov_align.py.
//
// HOW TO RUN  Plugins > Macros > Run... and pick this file  (or File > Open it, then Language > IJ1 Macro, then Run)
//
//  Day 0 (once)
//   a) Reference:   reference = any image of the FOV (e.g. ...Reference.tif), folder = Day-0 T-series.
//                   -> saves <folder above the T-series>/FOV_alignment/<T-series>_Ch2_meanproj.tif
//                      (one slice per plane; the Day-0 Z focus is stored inside the tif).
//                      This file is THE reference from now on.
//   b) Calibrate:   reference = that meanproj.tif, folder = Day-0 z-stack (same session),
//                   tick "Day 0 calibration".
//                   -> saves <meanproj>_zcalib.json next to it: how deep each plane sits
//                      relative to the Z focus (a difference, so it does not depend on Z zeroing).
//  Every session
//   c) Take a z-stack around the planes (e.g. 5 um steps), run with reference = meanproj.tif,
//      folder = today's z-stack (optionally type the current Z focus).
//      -> "Set Z focus to ... um" and the XY offset. Move, then record the T-series.
//   d) Optional: run with folder = a short T-series to confirm XY per plane.
//
// Output: Log window (numbers), overlay stack (ref = magenta, today = green, white = match),
// and for a z-stack a plot of match vs depth.

// ---- main ----
	curZ = NaN; doCalib = false;
	args = getArgument();
	if (args != "") {   // ref|folder|channel|projection|outFolder or "default"|doCalib(0/1)[|currentZ]
		a = split(args, "|");
		refPath = a[0]; dir = a[1]; ch = a[2]; proj = a[3]; outDir = a[4];
		doCalib = (a[5] == "1");
		if (a.length > 6) curZ = parseFloat(a[6]);
	} else {
		refPath = File.openDialog("Choose the REFERENCE image (Day-0 meanproj.tif, or a Reference.tif)");
		dir = getDirectory("Choose TODAY's folder (z-stack or T-series)");
		Dialog.create("FOV align");
		Dialog.addString("Channel (file name contains)", "Ch2");
		Dialog.addChoice("Projection for a T-series", newArray("Average Intensity", "Max Intensity"));
		Dialog.addCheckbox("Day 0 calibration (z-stack from the SAME session as the reference)", false);
		Dialog.addString("Current Z focus in um (optional)", "");
		Dialog.show();
		ch = Dialog.getString();
		proj = Dialog.getChoice();
		doCalib = Dialog.getCheckbox();
		zs = Dialog.getString();
		if (zs != "") curZ = parseFloat(zs);
		outDir = "default";
	}
	// outputs go to <folder above today's recording>/FOV_alignment/, e.g. Day0/FOV_alignment/
	dir = addSep(dir);
	if (outDir == "default") {
		parentDir = addSep(File.getParent(dir));
		outDir = parentDir + "FOV_alignment";
	}
	outDir = addSep(outDir);
	maxShift = 128;      // px; larger shifts are not searched

	setBatchMode(true);
	run("Close All");
	print("\\Clear");

	// ---------------- reference (one slice per plane) ----------------
	if (endsWith(toLowerCase(refPath), ".ome.tif")) {   // keep .ome.tif away from Bio-Formats
		run("TIFF Virtual Stack...", "open=[" + refPath + "]");
		vid = getImageID();
		run("Duplicate...", "title=reference duplicate");
		dupID = getImageID();
		selectImage(vid); close();
		selectImage(dupID);
	} else {
		open(refPath);
	}
	run("32-bit");
	rename("reference");
	refID = getImageID();
	nR = nSlices; W = getWidth(); H = getHeight();
	refInfo = infoFromTif(getMetadata("Info"));          // Z info stored by this macro / fov_align.py
	if (refInfo.length == 0) refInfo = readXmlInfo(File.getParent(refPath));   // else the Bruker xml
	refZ = Array.slice(refInfo, 4);
	refZfocus = refInfo[2];
	hasEtl = (refZ.length == nR && !isNaN(refZfocus));

	// ---------------- today ----------------
	todayInfo = readXmlInfo(dir);
	isZ = (todayInfo[1] == 1);
	// Read files with ImageJ's own TIFF reader (never Bio-Formats, whatever Fiji is set to),
	// one file at a time, adding into a running sum (mean) or max: low memory.
	list = getFileList(dir);
	Array.sort(list);
	files = newArray(0);
	for (i = 0; i < list.length; i++) {
		nm = list[i];
		if (indexOf(nm, ch) >= 0 && endsWith(toLowerCase(nm), ".tif") && indexOf(nm, "proj") < 0)   // skip our own *_meanproj.tif
			files = Array.concat(files, nm);
	}
	nT = files.length;
	if (nT == 0) exit("No .tif files containing '" + ch + "' in\n" + dir);
	op = "Add stack"; if (startsWith(proj, "Max")) op = "Max stack";
	for (f = 0; f < nT; f++) {
		showStatus("Loading file " + (f + 1) + "/" + nT);
		showProgress(f + 1, nT);
		run("TIFF Virtual Stack...", "open=[" + dir + files[f] + "]");
		fid = getImageID();
		if (f == 0) {
			nP = nSlices; w0 = getWidth(); h0 = getHeight();   // planes (T-series) or slices (z-stack) per file
			run("Duplicate...", "title=today duplicate");
			run("32-bit");
			todayID = getImageID();
		} else {
			if (nSlices != nP) exit("File " + files[f] + " has " + nSlices + " page(s); the first file had " + nP + ".");
			imageCalculator(op, todayID, fid);
		}
		selectImage(fid); close();
	}
	selectImage(todayID);
	if (op == "Add stack" && nT > 1) run("Divide...", "value=" + nT + " stack");
	if (w0 != W || h0 != H)
		run("Size...", "width=" + W + " height=" + H + " depth=" + nP + " average interpolation=Bilinear");
	rename("today");
	kind = "T-series"; if (isZ) kind = "z-stack";
	print("Reference: " + nR + " plane(s), " + W + " x " + H + " px");
	print("Today (" + kind + "): " + nP + " plane(s)/slice(s), " + nT + " file(s), " + w0 + " x " + h0 + " px");

	um = refInfo[0]; if (isNaN(um)) um = todayInfo[0];
	if (!isNaN(refInfo[0]) && !isNaN(todayInfo[0]) && abs(refInfo[0] - todayInfo[0]) / refInfo[0] > 0.01)
		print("WARNING: pixel size differs (ref " + d2s(refInfo[0], 3) + ", today " + d2s(todayInfo[0], 3) + " um/px). Check zoom.");
	todayZ = Array.slice(todayInfo, 4);
	hasTodayZ = (todayZ.length == nP);

	base = File.getName(substring(dir, 0, lengthOf(dir) - 1));
	if (!isZ) {
		tag = "mean"; if (startsWith(proj, "Max")) tag = "max";
		File.makeDirectory(outDir);
		projPath = outDir + base + "_" + ch + "_" + tag + "proj.tif";
		selectImage(todayID);
		run("Duplicate...", "title=save_tmp duplicate");
		Stack.getStatistics(cnt, mean, smin, smax);
		setMinAndMax(smin, smax);
		zText = "";
		for (q = 0; q < todayZ.length; q++) { if (q > 0) zText = zText + ","; zText = zText + d2s(todayZ[q], 4); }
		setMetadata("Info", "FOVALIGN_source=" + dir + "\nFOVALIGN_um=" + d2s(todayInfo[0], 6)
			+ "\nFOVALIGN_zfocus=" + d2s(todayInfo[2], 4) + "\nFOVALIGN_z=" + zText + "\n");
		run("16-bit");                      // 16-bit, same scaling for all planes: opens in any viewer
		saveAs("Tiff", projPath);
		close();
		print("Saved projection (" + nP + " plane(s)): " + projPath);
	}

	// ---------------- match every reference plane against every today plane ----------------
	N = 1; while (N < maxOf(W, H)) N = N * 2;
	for (i = 1; i <= nR; i++) prep(refID, i, "refN" + i, N);
	R = newArray(nR * nP); DX = newArray(nR * nP); DY = newArray(nR * nP);
	for (j = 1; j <= nP; j++) {
		showStatus("Matching slice " + j + "/" + nP);
		showProgress(j, nP);
		prep(todayID, j, "movN", N);
		for (i = 1; i <= nR; i++) {
			run("FD Math...", "image1=refN" + i + " operation=Correlate image2=movN result=corr do");
			peak = findPeak(maxShift);
			close();
			k = (i - 1) * nP + (j - 1);
			DX[k] = -peak[0]; DY[k] = -peak[1];      // a cell at (x,y) in the reference is at (x+dx, y+dy) today
			R[k] = matchR("refN" + i, "movN", DX[k], DY[k], W, H, N);
		}
		selectWindow("movN"); close();
	}

	// ---------------- best match per reference plane ----------------
	bestJ = newArray(nR); zBest = newArray(nR); good = newArray(nR);
	print("");
	for (i = 1; i <= nR; i++) {
		r = Array.slice(R, (i - 1) * nP, i * nP);
		if (isZ) r = smooth3(r);          // one odd slice cannot win
		j = 0;
		for (jj = 1; jj < nP; jj++) if (r[jj] > r[j]) j = jj;
		bestJ[i - 1] = j;
		k = (i - 1) * nP + j;
		good[i - 1] = (R[k] >= 0.3);
		zBest[i - 1] = NaN;
		line = "Ref " + planeLabel(i, refZ, refZfocus, hasEtl);
		if (isZ) {
			line = line + ": best match in today's z-stack at slice " + (j + 1);
			if (hasTodayZ) {
				zBest[i - 1] = parabolaPeak(todayZ, r, j);
				line = line + ", Z = " + d2s(zBest[i - 1], 1) + " um (today's readout)";
			}
		} else line = line + ": best match today plane " + (j + 1);
		print(line);
		line = "    r = " + d2s(R[k], 3) + ",  dx = " + d2s(DX[k], 1) + " px, dy = " + d2s(DY[k], 1) + " px";
		if (!isNaN(um)) line = line + "  (= " + d2s(DX[k] * um, 1) + " um, " + d2s(DY[k] * um, 1) + " um)";
		print(line);
		if (!good[i - 1]) print("    WARNING: weak match (r < 0.3): FOV too far off, other depth, or other spot.");
	}
	print("Sign: a cell at (x, y) in the reference is at (x+dx, y+dy) today (+x right, +y down).");

	// XY summary: median over reliable planes
	dxs = newArray(0); dys = newArray(0);
	for (i = 0; i < nR; i++) if (good[i] || nR == 1) {
		dxs = Array.concat(dxs, DX[i * nP + bestJ[i]]); dys = Array.concat(dys, DY[i * nP + bestJ[i]]);
	}
	summary = "";
	if (dxs.length > 0) {
		mdx = median(dxs); mdy = median(dys);
		summary = "XY: today is offset by dx = " + d2s(mdx, 1) + " px, dy = " + d2s(mdy, 1) + " px";
		if (!isNaN(um)) summary = summary + "  (= " + d2s(mdx * um, 1) + " um, " + d2s(mdy * um, 1) + " um)";
	} else summary = "XY: no reliable match (all r < 0.3).";

	// ---------------- Z focus ----------------
	calibPath = substring(refPath, 0, lastIndexOf(refPath, ".")) + "_zcalib.json";
	zSummary = "";
	if (isZ && hasTodayZ) {
		if (doCalib) {
			if (isNaN(refZfocus)) exit("Calibration needs the Z focus of the reference T-series.\nUse a meanproj.tif made by this macro from the Day-0 T-series (it stores the Z focus).");
			rel = newArray(nR); rs = newArray(nR);
			for (i = 0; i < nR; i++) { rel[i] = zBest[i] - refZfocus; rs[i] = R[i * nP + bestJ[i]]; }
			writeCalib(calibPath, rel, rs, refZfocus, dir);
			print("");
			print("CALIBRATION (Day 0): depth of each plane relative to the Z focus");
			for (i = 0; i < nR; i++) {
				w = ""; if (!good[i]) w = "   (weak match)";
				print("  " + planeLabel(i + 1, refZ, refZfocus, hasEtl) + ": " + d2s(rel[i], 1) + " um" + w);
			}
			print("Saved: " + calibPath);
			zSummary = "Calibration saved.";
		} else if (File.exists(calibPath)) {
			rel = readCalib(calibPath);
			if (rel.length != nR) exit("Calibration file has " + rel.length + " planes, reference has " + nR + ".");
			implied = newArray(nR); use = newArray(0);
			print("");
			print("Z FOCUS that puts each Day-0 plane back (today's readout):");
			for (i = 0; i < nR; i++) {
				implied[i] = zBest[i] - rel[i];
				w = ""; if (!good[i]) w = "   (weak match, not used)";
				print("  " + planeLabel(i + 1, refZ, refZfocus, hasEtl) + ": " + d2s(implied[i], 1) + " um" + w);
				if (good[i]) use = Array.concat(use, implied[i]);
			}
			if (use.length == 0) use = implied;
			target = median(use);
			Array.getStatistics(use, mn, mx);
			zSummary = "Set Z focus to " + d2s(target, 1) + " um  (planes agree within " + d2s(mx - mn, 1) + " um)";
			if (!isNaN(curZ)) zSummary = zSummary + "\n   = move " + d2s(target - curZ, 1) + " um from " + d2s(curZ, 1) + " um";
			if (mx - mn > 10) zSummary = zSummary + "\n   NOTE: planes disagree by >10 um (tilt, ETL change or bad match). Check the plot.";
		} else {
			zSummary = "No Z calibration found:\n" + calibPath + "\nRun once on the Day-0 z-stack with 'Day 0 calibration' ticked.";
		}
	}
	print("");
	if (zSummary != "") print("==> " + zSummary);
	print("==> " + summary);

	// ---------------- figures ----------------
	for (i = 1; i <= nR; i++) {
		k = (i - 1) * nP + bestJ[i - 1];
		selectImage(todayID); setSlice(bestJ[i - 1] + 1);
		run("Duplicate...", "title=mov_tmp");
		selectImage(refID); setSlice(i);
		run("Duplicate...", "title=ref_tmp");
		rgbOverlay("ref_tmp", "mov_tmp", "ov_" + i + "a ref plane " + i + " vs today " + (bestJ[i - 1] + 1) + " BEFORE");
		selectWindow("mov_tmp");
		run("Translate...", "x=" + round(-DX[k]) + " y=" + round(-DY[k]) + " interpolation=None");
		rgbOverlay("ref_tmp", "mov_tmp", "ov_" + i + "b ref plane " + i + " AFTER shift back (r=" + d2s(R[k], 2) + ")");
		selectWindow("mov_tmp"); close();
		selectWindow("ref_tmp"); close();
	}
	run("Images to Stack", "name=[FOV overlays (ref=magenta, today=green)] title=ov_ use");
	if (isZ) {
		x = todayZ; xl = "today Z (um)";
		if (!hasTodayZ) { x = Array.getSequence(nP); xl = "slice"; }
		Plot.create("Match vs depth", xl, "match r");
		cols = newArray("blue", "red", "green", "magenta", "orange", "cyan");
		for (i = 1; i <= nR; i++) {
			Plot.setColor(cols[(i - 1) % cols.length]);
			ri = Array.slice(R, (i - 1) * nP, i * nP);
			ri = smooth3(ri);
			Plot.add("line", x, ri);
		}
		Plot.addLegend(legendText(nR), "Auto");
		Plot.show();
	}
	for (i = 1; i <= nR; i++) { selectWindow("refN" + i); close(); }
	selectImage(refID); close();
	selectImage(todayID); close();
	setBatchMode("exit and display");
	selectWindow("Log");
	if (getArgument() == "") {
		msg = "";
		if (zSummary != "") msg = zSummary + "\n\n";
		showMessage("FOV align", msg + summary + "\n\n(details in the Log window)");
	}
// ---- end of main ----

// ======================= helpers =======================
function addSep(d) {
	if (!endsWith(d, "/") && !endsWith(d, "\\")) d = d + File.separator;
	return d;
}

function planeLabel(i, refZ, zf, hasEtl) {
	s = "plane " + i;
	if (hasEtl) s = s + " (ETL " + d2s(refZ[i - 1] - zf, 0) + ")";
	return s;
}

function legendText(n) {
	s = "";
	for (i = 1; i <= n; i++) { if (i > 1) s = s + "\t"; s = s + "ref plane " + i; }
	return s;
}

function median(a) {
	b = Array.copy(a); Array.sort(b); n = b.length;
	if (n % 2 == 1) return b[(n - 1) / 2];
	return (b[n / 2 - 1] + b[n / 2]) / 2;
}

function smooth3(a) {
	n = a.length; b = newArray(n);
	for (i = 0; i < n; i++) {
		l = a[maxOf(i - 1, 0)]; r = a[minOf(i + 1, n - 1)];
		b[i] = (l + a[i] + r) / 3;
	}
	return b;
}

// sub-slice refinement of the best z from the (smoothed) r curve
function parabolaPeak(z, r, j) {
	if (j > 0 && j < r.length - 1) {
		den = r[j - 1] - 2 * r[j] + r[j + 1];
		if (den < 0) {
			off = 0.5 * (r[j - 1] - r[j + 1]) / den;
			return z[j] + off * (z[j + 1] - z[j - 1]) / 2;
		}
	}
	return z[j];
}

// slice s of image id -> background-subtracted (high-pass), normalized, padded to N x N, titled newName
function prep(id, s, newName, N) {
	selectImage(id); setSlice(s);
	run("Duplicate...", "title=" + newName);
	run("32-bit");
	run("Duplicate...", "title=bg_tmp");
	run("Gaussian Blur...", "sigma=20");
	imageCalculator("Subtract", newName, "bg_tmp");
	selectWindow("bg_tmp"); close();
	selectWindow(newName);
	getStatistics(area, mean, min, max, std);
	run("Subtract...", "value=" + mean);
	run("Divide...", "value=" + std);
	if (getWidth() != N || getHeight() != N)
		run("Canvas Size...", "width=" + N + " height=" + N + " position=Center zero");
}

// correlation maximum within +-lim px of the centre, relative to the centre, sub-pixel
function findPeak(lim) {
	w = getWidth(); h = getHeight();
	cx = w / 2; cy = h / 2;
	lim = minOf(lim, minOf(cx, cy) - 2);
	px = cx; py = cy; best = -1e30;
	for (y = cy - lim; y <= cy + lim; y++)
		for (x = cx - lim; x <= cx + lim; x++) {
			v = getPixel(x, y);
			if (v > best) { best = v; px = x; py = y; }
		}
	l = getPixel(px - 1, py); r = getPixel(px + 1, py); den = l - 2 * best + r;
	sx = 0; if (den != 0) sx = 0.5 * (l - r) / den;
	u = getPixel(px, py - 1); d = getPixel(px, py + 1); den = u - 2 * best + d;
	sy = 0; if (den != 0) sy = 0.5 * (u - d) / den;
	peakX = px + sx - cx; peakY = py + sy - cy;   // old ImageJ: newArray() args must start with a plain value
	return newArray(peakX, peakY);
}

// Pearson r between reference and today's image after shifting today back, ignoring borders
function matchR(a, b, dx, dy, W, H, N) {
	selectWindow(b);
	run("Duplicate...", "title=b_tmp");
	run("Translate...", "x=" + round(-dx) + " y=" + round(-dy) + " interpolation=None");
	m = 40 + maxOf(abs(round(dx)), abs(round(dy)));
	x0 = (N - W) / 2 + m; y0 = (N - H) / 2 + m; ww = W - 2 * m; hh = H - 2 * m;
	if (ww < 20 || hh < 20) { close(); return 0; }
	imageCalculator("Multiply create 32-bit", a, "b_tmp");
	makeRectangle(x0, y0, ww, hh); getStatistics(n, mab);
	close();
	selectWindow(a); makeRectangle(x0, y0, ww, hh); getStatistics(n, ma, mn, mx, sa); run("Select None");
	selectWindow("b_tmp"); makeRectangle(x0, y0, ww, hh); getStatistics(n, mb, mn, mx, sb);
	close();
	return (mab - ma * mb) / (sa * sb);
}

function rgbOverlay(refTitle, movTitle, title) {
	selectWindow(refTitle); run("Duplicate...", "title=ov_ref_c");
	run("Enhance Contrast", "saturated=0.3"); run("8-bit");
	selectWindow(movTitle); run("Duplicate...", "title=ov_mov_c");
	run("Enhance Contrast", "saturated=0.3"); run("8-bit");
	run("Merge Channels...", "c2=ov_mov_c c6=ov_ref_c create");
	cid = getImageID();
	run("RGB Color");
	rename(title);
	selectImage(cid); close();
}

// Z info stored in a meanproj.tif made by this macro / fov_align.py: same layout as readXmlInfo,
// or an empty array if the tif has none
function infoFromTif(txt) {
	um = NaN; zf = NaN; zs = newArray(0); found = 0;
	lines = split(txt, "\n");
	for (i = 0; i < lines.length; i++) {
		l = trimStr(lines[i]);
		if (startsWith(l, "FOVALIGN_um=")) { um = parseFloat(substring(l, 12)); found = 1; }
		if (startsWith(l, "FOVALIGN_zfocus=")) zf = parseFloat(substring(l, 16));
		if (startsWith(l, "FOVALIGN_z=") && lengthOf(l) > 11) {
			parts = split(substring(l, 11), ",");
			for (k = 0; k < parts.length; k++) zs = Array.concat(zs, parseFloat(parts[k]));
		}
	}
	if (found == 0) {
		out = newArray(0);
	} else {
		out = Array.concat(newArray(um, 0, zf, zs.length), zs);
	}
	return out;
}

// Bruker xml in folder (or its parent): [um/px, isZSeries, Z focus of 1st frame, n, z_1..z_n]
// z = Z focus + ETL offset of each frame in the first cycle
function readXmlInfo(folder) {
	// (no 'return' inside an unbraced loop: the macro interpreter then loses the returned array)
	folder = addSep(folder);
	xml = "";
	for (k = 0; k < 2; k++) {
		if (xml == "" && File.isDirectory(folder)) {
			lst = getFileList(folder);
			for (i = 0; i < lst.length; i++) {
				if (xml == "" && endsWith(lst[i], ".xml") && indexOf(lst[i], "VoltageRecording") < 0) {
					xml = folder + lst[i];
				}
			}
		}
		folder = addSep(File.getParent(folder));
	}
	if (xml == "") {
		info = newArray(NaN, 0, NaN, 0);
	} else {
		info = parseXml(File.openAsString(xml));
	}
	return info;
}

function parseXml(s) {
	um = NaN;
	j = indexOf(s, "key=\"micronsPerPixel\"");
	if (j >= 0) {
		key = "XAxis\" value=\"";
		j = indexOf(s, key, j);
		if (j >= 0) { j = j + lengthOf(key); um = parseFloat(substring(s, j, indexOf(s, "\"", j))); }
	}
	isZ = 0; zfocus = NaN; zs = newArray(0);
	a = indexOf(s, "<Sequence ");
	if (a >= 0) {
		b = indexOf(s, "</Sequence>", a);
		seq = substring(s, a, b);
		head = substring(seq, 0, indexOf(seq, ">"));
		if (indexOf(head, "type=\"ZSeries") >= 0) isZ = 1;
		key = "<SubindexedValues index=\"ZAxis\">";
		// Prairie View only writes values that changed: a frame without a ZAxis block keeps the
		// previous one, and the first frame falls back to the global state written before <Sequence>
		zLast = NaN; zfLast = NaN;
		hdr = substring(s, 0, a);
		zb = lastIndexOf(hdr, key);
		if (zb >= 0) {
			blk = substring(hdr, zb, indexOf(hdr, "</SubindexedValues>", zb));
			zfLast = zFirstValue(blk); zLast = zSumValues(blk);
		}
		f = indexOf(seq, "<Frame ");
		while (f >= 0) {
			e = indexOf(seq, "</Frame>", f);
			fr = substring(seq, f, e);
			zb = indexOf(fr, key);
			if (zb >= 0) {
				blk = substring(fr, zb, indexOf(fr, "</SubindexedValues>", zb));
				zfLast = zFirstValue(blk); zLast = zSumValues(blk);
			}
			zs = Array.concat(zs, zLast);
			if (isNaN(zfocus)) zfocus = zfLast;
			f = indexOf(seq, "<Frame ", e);
		}
		if (zs.length > 0) { if (isNaN(zs[0])) zs = newArray(0); }   // no Z anywhere: report none
	}
	return Array.concat(newArray(um, isZ, zfocus, zs.length), zs);
}

// first value="..." of a ZAxis block (the Z Focus motor)
function zFirstValue(blk) {
	out = NaN;
	v = indexOf(blk, "value=\"");
	if (v >= 0) { v = v + 7; out = parseFloat(substring(blk, v, indexOf(blk, "\"", v))); }
	return out;
}

// sum of all value="..." of a ZAxis block (Z Focus + ETL offset)
function zSumValues(blk) {
	sum = 0;
	v = indexOf(blk, "value=\"");
	while (v >= 0) {
		v = v + 7; w = indexOf(blk, "\"", v);
		sum = sum + parseFloat(substring(blk, v, w));
		v = indexOf(blk, "value=\"", w);
	}
	return sum;
}

// calibration file, same format as fov_align.py
function writeCalib(path, rel, rs, zf, zdir) {
	s = "{\n \"plane_depth_rel_to_zfocus_um\": [\n";
	for (i = 0; i < rel.length; i++) { s = s + "  " + d2s(rel[i], 2); if (i < rel.length - 1) s = s + ","; s = s + "\n"; }
	s = s + " ],\n \"match_r\": [\n";
	for (i = 0; i < rs.length; i++) { s = s + "  " + d2s(rs[i], 3); if (i < rs.length - 1) s = s + ","; s = s + "\n"; }
	s = s + " ],\n \"day0_zfocus\": " + d2s(zf, 3) + ",\n \"day0_zstack\": \"" + replace(zdir, "\\", "/") + "\"\n}\n";
	File.saveString(s, path);
}

function readCalib(path) {
	s = File.openAsString(path);
	j = indexOf(s, "plane_depth_rel_to_zfocus_um");
	a = indexOf(s, "[", j); b = indexOf(s, "]", a);
	parts = split(substring(s, a + 1, b), ",");
	out = newArray(0);
	for (i = 0; i < parts.length; i++) {
		t = trimStr(parts[i]);
		if (lengthOf(t) > 0) out = Array.concat(out, parseFloat(t));
	}
	return out;
}

// strip spaces / tabs / line breaks at both ends (String.trim does not exist in older ImageJ)
function trimStr(s) {
	ws = " \t\r\n";
	a = 0; b = lengthOf(s);
	done = 0;
	while (done == 0) { if (a >= b) done = 1; else if (indexOf(ws, substring(s, a, a + 1)) >= 0) a++; else done = 1; }
	done = 0;
	while (done == 0) { if (b <= a) done = 1; else if (indexOf(ws, substring(s, b - 1, b)) >= 0) b--; else done = 1; }
	return substring(s, a, b);
}
