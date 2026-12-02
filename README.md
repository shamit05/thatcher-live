# The Thatcher Illusion, Live

A single-page class demo for Stanford PSYCH 30. Flip the eyes and mouth of a live webcam face, or of a photo, then rotate the whole picture. Upside down, the face looks surprisingly normal. Upright, it looks grotesque.

Everything runs in the browser. The camera and any photo stay on the device. There is no build step and no server.

## Run it locally

Camera access needs a secure page. `localhost` counts. Opening the file directly will not.

```bash
python3 -m http.server 8743
```

Then open `http://127.0.0.1:8743`.

The first load downloads MediaPipe Face Landmarker (about 4 MB) and its runtime from a CDN. Open the page a minute before class so that download can finish and the browser can cache it.

## Publish on GitHub Pages

Suggested repository: `thatcher-live` (or `thatcher-illusion-live` if that name is taken). The site is static files at the repository root (`index.html`, `app.js`, `styles.css`, `assets/`).

1. Push this project to the `main` branch.
2. On GitHub, open the repository **Settings**.
3. Open **Pages**.
4. Under **Build and deployment**, choose **Deploy from a branch**.
5. Set the branch to **main** and the folder to **/ (root)**.
6. Save. The site will be at `https://<user>.github.io/<repo>/`.

The camera works on that HTTPS address. It will not work on a plain `http://` host other than localhost.

## What to click during the talk

The picture starts upside down (180 degrees), which is the version that looks almost fine.

- **Animate** sweeps from 180 degrees to 0 so the class can watch the face turn grotesque. It takes about 10 seconds.
- **Upright** and **Upside down** jump to 0 and 180.
- **Eyes** and **Mouth** are on by default. **Eyebrows** is optional.
- **Side by side** shows the original next to the thatcherized face. Both rotate together.
- **Camera** / **Upload** switches the source. You can also drop a photo onto the page.
- **Sample portrait** loads a public-domain photograph if the room camera fails.
- Space starts and stops the animation. The left and right arrow keys nudge the angle.

## Sample portrait

`assets/sample-face.jpg` is a crop of the official White House photograph of Barack Obama by Pete Souza (December 6, 2012). It is a work of the United States federal government and is in the public domain.

Source: https://commons.wikimedia.org/wiki/File:President_Barack_Obama.jpg

## How the flip stays in place

For each eye, the region is an ellipse centered on the eye-contour landmarks (the lids, not the eyebrows). The mouth uses the outer lip landmarks. Each patch is mirrored through that region's own center, in the face's own vertical direction, so a tilted head still flips around the feature instead of around the image axes. A feathered ellipse hides the seam.

## Limitations

- One face is tracked.
- A near-profile face, a covered face, or a very small face in the frame may not lock on.
- Glasses, heavy bangs, and facial hair can leave a soft edge where the ellipse meets the skin.
- The first visit needs a network connection for the model and the MediaPipe runtime. After that, the browser cache is usually enough.
- Live tracking is smoother with the GPU. If the GPU delegate fails, the page falls back to CPU and may run at a lower frame rate.
- Phones need a tap on **Start camera**. The video element is `playsinline` for Safari.
