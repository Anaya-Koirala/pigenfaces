const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.28.2/full/";
importScripts(PYODIDE_URL + "pyodide.js");

let pyodide = null;
let bridge = null;

async function loadModule(name) {
  const response = await fetch(name, { cache: "no-cache" });
  if (!response.ok) {
    throw new Error(`Could not load ${name} (${response.status})`);
  }
  pyodide.FS.writeFile(`/home/pyodide/${name}`, await response.text());
}

async function init() {
  postMessage({ type: "status", message: "Loading Python..." });
  pyodide = await loadPyodide({ indexURL: PYODIDE_URL });

  postMessage({ type: "status", message: "Loading NumPy and Pillow..." });
  await pyodide.loadPackage(["numpy", "pillow"]);

  await loadModule("eigenfaces.py");
  await loadModule("bridge.py");
  pyodide.runPython("import sys; sys.path.insert(0, '/home/pyodide')");
  bridge = pyodide.pyimport("bridge");

  postMessage({ type: "ready" });
}

function writeFile(path, buffer) {
  pyodide.FS.mkdirTree(path.substring(0, path.lastIndexOf("/")));
  pyodide.FS.writeFile(path, new Uint8Array(buffer));
}

function toJs(proxy) {
  const result = proxy.toJs({ dict_converter: Object.fromEntries });
  proxy.destroy();
  return result;
}

const ready = init();
ready.catch((error) => {
  postMessage({
    type: "error",
    message: `Could not start Python: ${error.message || error}`,
  });
});

onmessage = async (event) => {
  const message = event.data;

  try {
    await ready;

    if (message.type === "train") {
      bridge.clear_dataset();
      for (const file of message.files) {
        writeFile(`/dataset/${file.path}`, file.buffer);
      }
      const result = toJs(
        bridge.run_train(message.num_eigenfaces, message.img_size),
      );
      postMessage({ type: "trained", ...result });
    }

    if (message.type === "classify") {
      writeFile("/input/image", message.buffer);
      const result = toJs(bridge.run_classify("/input/image"));
      postMessage({ type: "classified", ...result });
    }
  } catch (error) {
    postMessage({ type: "error", message: String(error.message || error) });
  }
};
