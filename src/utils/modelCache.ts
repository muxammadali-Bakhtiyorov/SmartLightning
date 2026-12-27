export interface CachedModelRecord {
  key: 'active';
  name: string;
  sizeBytes: number;
  normalize: boolean;
  defaultInputSize: number;
  preferWasm: boolean;
  source: 'builtin' | 'upload' | 'url';
  modelId?: string;
  buffer: ArrayBuffer;
  savedAt: number;
}

const DB_NAME = 'lumenpath_model_cache_v1';
const STORE_NAME = 'models';

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB unavailable'));
      return;
    }
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'key' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
  });
}

export async function saveCachedModel(record: Omit<CachedModelRecord, 'key' | 'savedAt'>): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      store.put({
        ...record,
        key: 'active',
        savedAt: Date.now(),
      } satisfies CachedModelRecord);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to cache model'));
    });
    db.close();
  } catch {
    // Gracefully skip caching in private/restricted browsers
  }
}

export async function loadCachedModel(): Promise<CachedModelRecord | null> {
  try {
    const db = await openDb();
    const result = await new Promise<CachedModelRecord | null>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get('active');
      req.onsuccess = () => resolve((req.result as CachedModelRecord | undefined) ?? null);
      req.onerror = () => reject(req.error ?? new Error('Failed to read cached model'));
    });
    db.close();
    return result;
  } catch {
    return null;
  }
}

export async function clearCachedModel(): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete('active');
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to clear model cache'));
    });
    db.close();
  } catch {
    // ignore
  }
}
