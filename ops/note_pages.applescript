-- Page count of the structuring note as Word lays it out: `make note-pages`, that is
--   osascript ops/note_pages.applescript [absolute path of the .docx]
-- (default: docs/Autocall_structuring_note.docx next to this ops/ folder).
--
-- Word opens the .docx read-only, repaginates it, computes the page statistic (compute statistics ... statistic pages),
-- closes it without saving, and quits only when it was not running before and no other document is open. The script
-- fails, and osascript then exits 1, when the note is longer than two pages; it also fails (exit 1, with its own message
-- on stderr) when the file is missing, when Word cannot open it, or when the note is already open in Word: closing that
-- copy without saving would discard its unsaved edits, so the script leaves it alone and asks to close it first.
-- Word may ask once to grant access to the folder (its macOS sandbox). Never run by the tests or by the refresh: it
-- drives Word on the desktop.

property maxPages : 2

on run argv
	if (count of argv) > 0 then
		set docPath to item 1 of argv
	else
		set opsDir to do shell script "dirname " & quoted form of (POSIX path of (path to me))
		set docPath to (do shell script "cd " & quoted form of opsDir & "/.. && pwd -P") & "/docs/Autocall_structuring_note.docx"
	end if
	try
		do shell script "test -f " & quoted form of docPath
	on error
		error "note-pages: no file at " & docPath & " (make note builds it)" number 2
	end try
	set docFile to POSIX file docPath
	set wasRunning to application "Microsoft Word" is running

	tell application "Microsoft Word"
		if wasRunning then
			repeat with d in documents
				if (posix full name of d) is docPath then error "note-pages: " & docPath & " is already open in Word; close it first (a close without saving would discard its unsaved edits)" number 3
			end repeat
		end if
		open docFile read only true
		set theDoc to missing value
		repeat with d in documents
			if (posix full name of d) is docPath then set theDoc to contents of d
		end repeat
		if theDoc is missing value then error "note-pages: Word did not open " & docPath number 4
		try
			repaginate theDoc
			set nPages to compute statistics theDoc statistic statistic pages
		on error errMsg number errNum
			close theDoc saving no
			error "note-pages: " & errMsg number errNum
		end try
		close theDoc saving no
		if (not wasRunning) and ((count of documents) is 0) then quit saving no
	end tell

	if nPages > maxPages then error "note-pages: " & docPath & " has " & nPages & " pages, more than " & maxPages number 1
	return "note-pages: " & docPath & " has " & nPages & " pages (limit " & maxPages & ")"
end run
